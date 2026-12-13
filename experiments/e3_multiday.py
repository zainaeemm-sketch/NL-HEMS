"""
E3 - Key comparisons repeated on representative days (Reviewer 3, point 1).

Days are built the same way as the paper's stress context: the base Milan
outdoor-temperature curve is lowered by a cold shift and an evening dip, and
the PV and non-HVAC load profiles are scaled. Day D4 is a Sunday (flat F3
tariff and weekend load shape).

Per day (N_s = 16, same seed): point-forecast plan, hard scenario bound
(K = 0), relaxed budget (alpha = 0.25, K = 4) and weights only (no chance
constraint); joint replay of the point-forecast plan for Delta_ref; every
committed plan evaluated on 64 independent scenarios.

Usage: python -m experiments.e3_multiday [time_limit_s] [day_id ...]
"""
import sys
import time

import numpy as np

from experiments.common import (WINDOW, SEED_TRAIN, SEED_TEST, N_TEST, provenance,
                                stress_context, parse, comfort_summary,
                                evaluate_plan, save_json, sol_brief)
from src.scenarios import generate_scenarios
from src.optimizer import solve_stochastic
from src.baselines import solve_deterministic

UTTERANCE = "Guests staying late, keep it warm but watch the bill."
N_S, SIGMA, KAPPA = 16, 4.0, 2.8
BUILDING = {"E_bat": 10.0, "P_bat": 5.0, "kappa": KAPPA}

DAYS = {
    "D0": {"label": "Reference day (paper)", "cold": 4.0, "dip": 3.0,
           "pv_scale": 1.0, "load_scale": 1.0, "weekday": 2},
    "D1": {"label": "Cold, cloudy, high demand", "cold": 6.0, "dip": 3.0,
           "pv_scale": 0.3, "load_scale": 1.3, "weekday": 2},
    "D2": {"label": "Cold, sunny", "cold": 6.0, "dip": 3.0,
           "pv_scale": 1.0, "load_scale": 1.0, "weekday": 2},
    "D3": {"label": "Mild, sunny, low demand", "cold": 2.0, "dip": 2.0,
           "pv_scale": 1.0, "load_scale": 0.8, "weekday": 2},
    "D4": {"label": "Mild, cloudy, Sunday", "cold": 3.0, "dip": 2.0,
           "pv_scale": 0.4, "load_scale": 1.0, "weekday": 6},
}


def run_day(day_id: str, tl: float):
    spec = DAYS[day_id]
    ctx_kw = {k: spec[k] for k in ("cold", "dip", "pv_scale", "load_scale", "weekday")}
    intent, theta, a_z = parse(UTTERANCE)
    ctx = stress_context(**ctx_kw)
    train = generate_scenarios(ctx, N_s=N_S, sigma_Tout=SIGMA, seed=SEED_TRAIN)
    test = generate_scenarios(ctx, N_s=N_TEST, sigma_Tout=SIGMA, seed=SEED_TEST)

    det = solve_deterministic(theta, ctx, guest_window=WINDOW, building=BUILDING,
                              time_limit_s=30.0)
    plans = {"point_forecast": det}
    prev_y, prev_u = det.get("y"), det.get("ubat")
    for name, a in (("hard_K0", 0.0), ("relaxed_K4", 0.25), ("weights_only", 1.0)):
        sol = solve_stochastic(theta, train, alpha=a, guest_window=WINDOW,
                               building=BUILDING, time_limit_s=tl,
                               hint_y=prev_y, hint_ubat=prev_u)
        plans[name] = sol
        if sol.get("feasible"):
            prev_y, prev_u = sol["y"], sol["ubat"]
    thr = next((p["T_min_effective"] for p in plans.values() if p.get("feasible")), None)
    rep = (evaluate_plan(theta, det, train, BUILDING, thr, time_limit_s=tl)
           if det.get("feasible") else {"feasible": False})
    sp = plans["relaxed_K4"]
    delta = None
    if rep.get("feasible") and sp.get("feasible"):
        L_r, U_r, L_s, U_s = rep["best_bound"], rep["objective"], sp["best_bound"], sp["objective"]
        delta = {"lower": L_r - U_s, "upper": U_r - L_s,
                 "lower_pct_of_replay": 100 * (L_r - U_s) / U_r,
                 "upper_pct_of_replay": 100 * (U_r - L_s) / U_r,
                 "certified_positive": (L_r - U_s) > 0}
    rows = {}
    for name, plan in plans.items():
        r = {"train": sol_brief(plan)}
        if plan.get("feasible"):
            if name != "point_forecast":
                r["train"].update(comfort_summary(plan, thr))
            r["oos"] = evaluate_plan(theta, plan, test, BUILDING, thr, time_limit_s=45.0)
        rows[name] = r
    return {"day": day_id, **spec,
            "forecast_summary": {"T_out_window_min": float(np.min(ctx["T_out"][WINDOW[0]:WINDOW[1] + 1])),
                                 "T_out_mean": float(np.mean(ctx["T_out"])),
                                 "pv_kwh": float(np.sum(ctx["PV"])),
                                 "load_kwh": float(np.sum(ctx["load"])),
                                 "price_mean": float(np.mean(ctx["price"]))},
            "T_min_enforced": thr, "point_forecast_replay_train": rep,
            "delta_ref_vs_K4": delta, "controllers": rows}


if __name__ == "__main__":
    tl = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    ids = sys.argv[2:] or list(DAYS)
    for d in ids:
        t0 = time.time()
        res = {"experiment": "E3 representative days", "provenance": provenance(),
               "settings": {"utterance": UTTERANCE, "N_s": N_S, "sigma_Tout": SIGMA,
                            "kappa_kW": KAPPA, "time_limit_s": tl, "seed_train": SEED_TRAIN,
                            "seed_test": SEED_TEST, "N_test": N_TEST, "window": WINDOW},
               "result": run_day(d, tl)}
        res["elapsed_s"] = time.time() - t0
        save_json(f"e3_{d}.json", res)
        c = res["result"]["controllers"]
        print(d, {k: (v.get("oos", {}).get("rfr_pct"), v.get("oos", {}).get("energy_cost_eur_mean"))
                  for k, v in c.items()}, "delta", res["result"]["delta_ref_vs_K4"])
