"""
E5 - Re-planning demonstration for real-time disturbances (Reviewer 2, point 6).

Open loop:   the day-ahead plan (HVAC on/off, battery mode) is followed all day.
Re-planning: every REPLAN_EVERY hours the remaining day is re-optimized from the
             measured state (indoor and thermal-mass temperature, state of charge,
             last HVAC state). The forecast for the remaining hours is shifted by
             the latest observed forecast error, decayed with the AR(1)
             persistence rho of the scenario model (its conditional mean).

Both are simulated on the same 12 "actual" days, drawn from the independent
test ensemble (seed 7). Within each block the battery power is dispatched
against the actual data of that block, and must end the block at least at the
lowest state of charge the plan expected for that time; the last block must
end the day at the starting state of charge (5 kWh). The same simulation is
used for both strategies, so the difference is due to re-planning alone.

Usage: python -m experiments.e5_replanning [n_actual_days]
"""
import sys
import time

import numpy as np

from experiments.common import (WINDOW, SEED_TRAIN, SEED_TEST, provenance,
                                stress_context, parse, save_json)
from src.scenarios import generate_scenarios
from src.optimizer import solve_stochastic

UTTERANCE = "Guests staying late, keep it warm but watch the bill."
COLD, DIP, SIGMA, KAPPA, RHO = 4.0, 3.0, 4.0, 2.8, 0.6
E_BAT = 10.0
BUILDING = {"E_bat": E_BAT, "P_bat": 5.0, "kappa": KAPPA}
H = 24
REPLAN_EVERY = 4
N_DAYAHEAD, TL_DAYAHEAD = 16, 120.0
N_REPLAN, TL_REPLAN = 8, 30.0


def slice_scen(s, t0, t1):
    return {k: (np.asarray(v)[t0:t1] if k in ("T_out", "price", "PV", "load", "d") else v)
            for k, v in s.items()}


def conditional_forecast(base: dict, actual: dict, t0: int) -> dict:
    """Base forecast for hours t0..H-1, shifted by the last observed error."""
    f = {k: np.asarray(base[k], dtype=float)[t0:].copy() for k in ("T_out", "price", "PV", "load")}
    f["d"] = np.asarray(base["d"])[t0:]
    if t0 > 0:
        k = np.arange(1, H - t0 + 1)
        decay = RHO ** k
        eT = actual["T_out"][t0 - 1] - base["T_out"][t0 - 1]
        f["T_out"] = f["T_out"] + eT * decay
        for s in ("price", "PV", "load"):
            b = base[s][t0 - 1]
            rel = (actual[s][t0 - 1] / b - 1.0) if b > 1e-9 else 0.0
            f[s] = np.maximum(0.0, f[s] * (1.0 + rel * decay))
    f["horizon"] = H - t0
    return f


def window_from(t0):
    ws, we = WINDOW
    if we <= t0:
        return None
    return (max(0, ws - t0), we - t0)


def plan_from(theta, alpha, state, t0, forecast, n_s, tl, seed):
    scen = generate_scenarios(forecast, N_s=n_s, sigma_Tout=SIGMA, seed=seed)
    bld = {**BUILDING, "T_in_init": state["T_in"], "T_m_init": state["T_m"],
           "SoC_init_frac": state["SoC"] / E_BAT, "SoC_terminal_min_frac": 0.5,
           "y_init": state["y"]}
    return solve_stochastic(theta, scen, alpha=alpha, guest_window=window_from(t0),
                            building=bld, time_limit_s=tl)


def simulate_block(theta, plan, plan_t0, actual, state, t0, t1):
    """Apply the plan's first-stage decisions for hours t0..t1-1 on actual data."""
    o = t0 - plan_t0
    y = plan["y"][o:o + (t1 - t0)]
    u = plan["ubat"][o:o + (t1 - t0)]
    soc_target = (0.5 if t1 == H else
                  float(np.min(plan["SoC"][:, o + (t1 - t0)])) / E_BAT)
    soc_target = min(soc_target, 0.95)
    bld = {**BUILDING, "T_in_init": state["T_in"], "T_m_init": state["T_m"],
           "SoC_init_frac": state["SoC"] / E_BAT,
           "SoC_terminal_min_frac": soc_target, "y_init": state["y"]}
    sc = [{**slice_scen(actual, t0, t1), "prob": 1.0}]
    sol = solve_stochastic(theta, sc, alpha=1.0, guest_window=None, building=bld,
                           time_limit_s=10.0, fix_y=y, fix_ubat=u)
    if not sol.get("feasible"):   # fall back: drop the intermediate SoC target
        bld["SoC_terminal_min_frac"] = 0.1 if t1 < H else 0.5
        sol = solve_stochastic(theta, sc, alpha=1.0, guest_window=None, building=bld,
                               time_limit_s=10.0, fix_y=y, fix_ubat=u)
    new_state = {"T_in": float(sol["T_in"][0, -1]), "T_m": float(sol["T_m"][0, -1]),
                 "SoC": float(sol["SoC"][0, -1]), "y": int(y[-1])}
    seg = {"T_in": sol["T_in"][0, 1:], "y": y, "cost": float(sol["energy_cost_eur"][0]),
           "SoC_end": new_state["SoC"], "status": sol.get("status")}
    return new_state, seg


def run_strategy(theta, alpha, dayahead, base, actual, replan: bool, seed0: int):
    state = {"T_in": 21.0, "T_m": 21.0, "SoC": 5.0, "y": 0}
    plan, plan_t0 = dayahead, 0
    T_path, y_path, cost, statuses, replans = [21.0], [], 0.0, [], 0
    for t0 in range(0, H, REPLAN_EVERY):
        t1 = min(H, t0 + REPLAN_EVERY)
        if replan and t0 > 0:
            new = plan_from(theta, alpha, state, t0, conditional_forecast(base, actual, t0),
                            N_REPLAN, TL_REPLAN, seed0 + t0)
            if new.get("feasible"):
                plan, plan_t0 = new, t0
                replans += 1
            statuses.append(new.get("status"))
        state, seg = simulate_block(theta, plan, plan_t0, actual, state, t0, t1)
        T_path += list(seg["T_in"]); y_path += list(seg["y"]); cost += seg["cost"]
    return {"T_in": np.array(T_path), "y": np.array(y_path), "energy_cost_eur": cost,
            "SoC_end": state["SoC"], "replans_applied": replans, "replan_statuses": statuses}


def run(n_days: int):
    intent, theta, a_z = parse(UTTERANCE)
    base = stress_context(cold=COLD, dip=DIP)
    train = generate_scenarios(base, N_s=N_DAYAHEAD, sigma_Tout=SIGMA, seed=SEED_TRAIN)
    dayahead = solve_stochastic(theta, train, alpha=a_z, guest_window=WINDOW,
                                building=BUILDING, time_limit_s=TL_DAYAHEAD)
    thr = dayahead["T_min_effective"]
    actuals = generate_scenarios(base, N_s=n_days, sigma_Tout=SIGMA, seed=SEED_TEST)
    rows = []
    for i, act in enumerate(actuals):
        r = {"day": i}
        for name, rp in (("open_loop", False), ("replanning", True)):
            s = run_strategy(theta, a_z, dayahead, base, act, rp, seed0=1000 + 100 * i)
            v = int(np.sum(s["T_in"][WINDOW[0] + 1: WINDOW[1] + 1] < thr - 1e-6))
            r[name] = {"viol_hours": v, "viol_min": 60 * v,
                       "min_T_in_window": float(np.min(s["T_in"][WINDOW[0] + 1: WINDOW[1] + 1])),
                       "energy_cost_eur": s["energy_cost_eur"], "SoC_end": s["SoC_end"],
                       "replans_applied": s["replans_applied"],
                       "replan_statuses": s["replan_statuses"],
                       "T_in": s["T_in"], "y": s["y"]}
        rows.append(r)
        print(i, {k: (r[k]["viol_min"], round(r[k]["energy_cost_eur"], 3)) for k in ("open_loop", "replanning")},
              flush=True)
    summ = {}
    for name in ("open_loop", "replanning"):
        vm = [r[name]["viol_min"] for r in rows]
        ce = [r[name]["energy_cost_eur"] for r in rows]
        summ[name] = {"mean_viol_min": float(np.mean(vm)),
                      "days_without_violation": int(sum(1 for x in vm if x == 0)),
                      "mean_energy_cost_eur": float(np.mean(ce))}
    return {"experiment": "E5 re-planning demonstration", "provenance": provenance(),
            "settings": {"utterance": UTTERANCE, "alpha_z": a_z,
                         "K_dayahead": int(np.floor(N_DAYAHEAD * a_z)),
                         "K_replan": int(np.floor(N_REPLAN * a_z)),
                         "cold": COLD, "dip": DIP, "sigma_Tout": SIGMA, "kappa_kW": KAPPA,
                         "rho": RHO, "replan_every_h": REPLAN_EVERY,
                         "N_dayahead": N_DAYAHEAD, "tl_dayahead_s": TL_DAYAHEAD,
                         "N_replan": N_REPLAN, "tl_replan_s": TL_REPLAN,
                         "n_actual_days": n_days, "seed_actual": SEED_TEST,
                         "T_min_enforced": thr},
            "dayahead": {"status": dayahead.get("status"), "objective": dayahead.get("objective"),
                         "best_bound": dayahead.get("best_bound")},
            "summary": summ, "days": rows}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    res = run(n)
    res["elapsed_s"] = time.time() - t0
    save_json("e5_replanning.json", res)
    print(res["summary"])
