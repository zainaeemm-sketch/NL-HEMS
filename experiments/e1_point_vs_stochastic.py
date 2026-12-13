"""
E1 - Point-forecast reference versus scenario-based schedule (revised paper: Table 9, Figure 5),
re-run with the corrected model (end-of-day battery condition).

Adds, for Reviewer 2 and 3:
  * out-of-sample evaluation of every committed plan on 64 independent
    scenarios (seed 7), with net energy cost in EUR;
  * saved trajectories for the time-series figure (R3.2).

Usage: python -m experiments.e1_point_vs_stochastic [time_limit_s] [tag]
"""
import sys
import time

import numpy as np

from experiments.common import (WINDOW, SEED_TRAIN, SEED_TEST, N_TEST, provenance,
                                stress_context, parse, comfort_summary,
                                evaluate_plan, save_json, save_traj, sol_brief)
from src.scenarios import generate_scenarios
from src.optimizer import solve_stochastic
from src.baselines import solve_deterministic

TL = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
TAG = sys.argv[2] if len(sys.argv) > 2 else "main"

UTTERANCE = "Guests staying late, keep it warm but watch the bill."
N_S, ALPHA_MANUAL = 32, 0.30
COLD, DIP, SIGMA, KAPPA = 4.0, 3.0, 4.0, 2.8
BUILDING = {"E_bat": 10.0, "P_bat": 5.0, "kappa": KAPPA}


def run(ctx_kwargs=None, tag=TAG, tl=TL, n_s=N_S, save_trajectories=True):
    ctx_kwargs = ctx_kwargs or {"cold": COLD, "dip": DIP}
    intent, theta, a_z = parse(UTTERANCE)
    ctx = stress_context(**ctx_kwargs)
    train = generate_scenarios(ctx, N_s=n_s, sigma_Tout=SIGMA, seed=SEED_TRAIN)
    test = generate_scenarios(ctx, N_s=N_TEST, sigma_Tout=SIGMA, seed=SEED_TEST)

    t0 = time.time()
    det = solve_deterministic(theta, ctx, guest_window=WINDOW, building=BUILDING,
                              time_limit_s=min(30.0, tl))
    t_det = time.time() - t0
    t0 = time.time()
    hard = solve_stochastic(theta, train, alpha=0.0, guest_window=WINDOW,
                            building=BUILDING, time_limit_s=tl,
                            hint_y=det.get("y"), hint_ubat=det.get("ubat"))
    t_hard = time.time() - t0
    t0 = time.time()
    sp = solve_stochastic(theta, train, alpha=ALPHA_MANUAL, guest_window=WINDOW,
                          building=BUILDING, time_limit_s=tl,
                          hint_y=hard.get("y"), hint_ubat=hard.get("ubat"))
    t_sp = time.time() - t0

    thr = hard.get("T_min_effective") or sp.get("T_min_effective")
    # Joint replay of the point-forecast plan on the training ensemble
    rep = evaluate_plan(theta, det, train, BUILDING, thr, time_limit_s=tl)
    # Out-of-sample evaluation of all three committed plans
    oos = {name: evaluate_plan(theta, plan, test, BUILDING, thr, time_limit_s=60.0)
           for name, plan in (("point_forecast", det), ("hard_alpha0", hard),
                              ("stochastic_alpha030", sp)) if plan.get("feasible")}

    L_rep, U_rep = rep.get("best_bound"), rep.get("objective")
    L_sp, U_sp = sp.get("best_bound"), sp.get("objective")
    delta = None
    if None not in (L_rep, U_rep, L_sp, U_sp):
        delta = {"lower": L_rep - U_sp, "upper": U_rep - L_sp,
                 "lower_pct_of_replay": 100 * (L_rep - U_sp) / U_rep,
                 "upper_pct_of_replay": 100 * (U_rep - L_sp) / U_rep,
                 "certified_positive": (L_rep - U_sp) > 0}

    res = {"experiment": "E1 point-forecast vs stochastic", "tag": tag,
           "settings": {"utterance": UTTERANCE, "N_s": n_s, "alpha_manual": ALPHA_MANUAL,
                        "K": int(np.floor(n_s * ALPHA_MANUAL)), "alpha_z": a_z,
                        "context": ctx_kwargs, "sigma_Tout": SIGMA, "kappa_kW": KAPPA,
                        "time_limit_s": tl, "seed_train": SEED_TRAIN,
                        "seed_test": SEED_TEST, "N_test": N_TEST, "window": WINDOW,
                        "T_min_theta": theta["T_min"], "T_min_enforced": thr,
                        "terminal_soc": "SoC(24) >= SoC(0) = 5 kWh in every scenario"},
           "provenance": provenance(),
           "deterministic_solve": {**sol_brief(det), "solve_s": t_det},
           "hard_alpha0": {**sol_brief(hard), "solve_s": t_hard,
                           **({k: v for k, v in comfort_summary(hard, thr).items()}
                              if hard.get("feasible") else {})},
           "stochastic_alpha030": {**sol_brief(sp), "solve_s": t_sp,
                                   **({k: v for k, v in comfort_summary(sp, thr).items()}
                                      if sp.get("feasible") else {})},
           "point_forecast_replay_train": rep,
           "delta_ref": delta,
           "out_of_sample": oos}
    save_json(f"e1_{tag}.json", res)
    if save_trajectories and det.get("feasible") and sp.get("feasible"):
        r = rep.get("_sol", {})
        o_pf = oos.get("point_forecast", {}).get("_sol", {})
        o_sp = oos.get("stochastic_alpha030", {}).get("_sol", {})
        save_traj(f"e1_{tag}_traj.npz",
                  hours=np.arange(25), T_min_eff=thr, window=np.array(WINDOW),
                  T_out_forecast=ctx["T_out"], price_forecast=ctx["price"],
                  pv_forecast=ctx["PV"],
                  pf_y=det["y"], pf_ubat=det["ubat"], sp_y=sp["y"], sp_ubat=sp["ubat"],
                  hard_y=hard.get("y"),
                  # training ensemble trajectories
                  pf_Tin=r.get("T_in"), pf_SoC=r.get("SoC"), pf_Pch=r.get("Pch"),
                  pf_Pdis=r.get("Pdis"),
                  sp_Tin=sp["T_in"], sp_SoC=sp["SoC"], sp_Pch=sp["Pch"], sp_Pdis=sp["Pdis"],
                  # out-of-sample trajectories
                  pf_oos_Tin=o_pf.get("T_in"), sp_oos_Tin=o_sp.get("T_in"),
                  pf_oos_SoC=o_pf.get("SoC"), sp_oos_SoC=o_sp.get("SoC"))
    return res


if __name__ == "__main__":
    r = run()
    print("det", r["deterministic_solve"]["status"], "hard", r["hard_alpha0"]["status"],
          "sp", r["stochastic_alpha030"]["status"], "replay", r["point_forecast_replay_train"]["status"])
    print("delta_ref", r["delta_ref"])
    for k, v in r["out_of_sample"].items():
        print("OOS", k, {x: v.get(x) for x in ("status", "cv_mean_min", "rfr_pct", "energy_cost_eur_mean")})
