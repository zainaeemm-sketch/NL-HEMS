"""
E2 - Violation budgets for one hedged intent (revised paper: Table 10), re-run with the
corrected model, plus a "weights only" controller with no chance constraint
(Reviewer 2, point 3).

Each panel: calibrate the harshest evening dip at which alpha = 0 is still
feasible, then solve controllers with distinct integer budgets K (alpha = K/N_s)
and the unconstrained controller, and evaluate every committed plan on 64
independent scenarios.

Usage: python -m experiments.e2_budgets <wscale> <N_s> [time_limit_s] [tag]
       wscale = 1.0 (design-default comfort weights) or 0.1 (weights x 0.1)
"""
import sys
import time

import numpy as np

from experiments.common import (WINDOW, SEED_TRAIN, SEED_TEST, N_TEST, provenance,
                                stress_context, parse, scaled_theta, comfort_summary,
                                evaluate_plan, save_json, sol_brief, gap_pct)
from src.scenarios import generate_scenarios
from src.optimizer import solve_stochastic
from src.baselines import solve_deterministic

UTTERANCE = "Try to keep it warm this evening if it isn't too expensive."
COLD, SIGMA, KAPPA = 4.0, 4.0, 2.2
BUILDING = {"E_bat": 10.0, "P_bat": 5.0, "kappa": KAPPA}
DIP_MAX, CAL_BUDGET = 12, 10.0


def calibrate(theta, n_s):
    rows = []
    for d in range(DIP_MAX, -1, -1):
        sc = generate_scenarios(stress_context(cold=COLD, dip=d), N_s=n_s,
                                sigma_Tout=SIGMA, seed=SEED_TRAIN)
        s0 = solve_stochastic(theta, sc, alpha=0.0, guest_window=WINDOW,
                              building=BUILDING, time_limit_s=CAL_BUDGET)
        rows.append({"dip": d, "alpha0_status": s0.get("status")})
        if s0.get("feasible"):
            return d, rows
    return None, rows


def run(wscale: float, n_s: int, tl: float, tag: str, dip: int | None = None,
        controllers=None, extra=None, price_spike: float = 1.0):
    intent, theta0, a_z = parse(UTTERANCE)
    theta = scaled_theta(theta0, wscale)
    probe = []
    if dip is None:
        dip, probe = calibrate(theta, n_s)
    ctx = stress_context(cold=COLD, dip=dip)
    if price_spike != 1.0:   # R2.3 stress: dearer electricity in the window
        pr = np.asarray(ctx["price"], dtype=float).copy()
        pr[WINDOW[0]:WINDOW[1] + 1] *= price_spike
        ctx["price"] = pr
    train = generate_scenarios(ctx, N_s=n_s, sigma_Tout=SIGMA, seed=SEED_TRAIN)
    test = generate_scenarios(ctx, N_s=N_TEST, sigma_Tout=SIGMA, seed=SEED_TEST)
    Kz = int(np.floor(n_s * a_z))
    if controllers is None:
        Ks = sorted({0, Kz, int(round(n_s * 0.125)), int(round(n_s * 0.25))})
        controllers = [("K=%d" % k, k / n_s) for k in Ks] + [("weights only (no constraint)", 1.0)]
    det = solve_deterministic(theta, ctx, guest_window=WINDOW, building=BUILDING)
    prev_y, prev_u = det.get("y"), det.get("ubat")
    rows = []
    for name, a in controllers:
        t0 = time.time()
        sol = solve_stochastic(theta, train, alpha=a, guest_window=WINDOW,
                               building=BUILDING, time_limit_s=tl,
                               hint_y=prev_y, hint_ubat=prev_u)
        row = {"controller": name, "alpha": a,
               "K": (int(np.floor(a * n_s)) if a < 1.0 else None),
               "is_alpha_z_budget": (a < 1.0 and int(np.floor(a * n_s)) == Kz),
               **sol_brief(sol), "solve_s": time.time() - t0}
        if sol.get("feasible"):
            prev_y, prev_u = sol["y"], sol["ubat"]
            thr = sol["T_min_effective"]
            cs = comfort_summary(sol, thr)
            row.update({"train_" + k: v for k, v in cs.items()})
            ev = evaluate_plan(theta, sol, test, BUILDING, thr, time_limit_s=60.0)
            row["oos"] = ev
        rows.append(row)
    res = {"experiment": "E2 violation budgets", "tag": tag, "provenance": provenance(),
           "settings": {"utterance": UTTERANCE, "alpha_z": a_z, "K_alpha_z": Kz,
                        "N_s": n_s, "wscale": wscale,
                        "lambda_min": theta["lambda_min"], "lambda_comf": theta["lambda_comf"],
                        "lambda_cost": theta.get("lambda_cost"), "cold": COLD,
                        "dip": dip, "sigma_Tout": SIGMA, "kappa_kW": KAPPA,
                        "time_limit_s": tl, "seed_train": SEED_TRAIN,
                        "seed_test": SEED_TEST, "N_test": N_TEST, "window": WINDOW,
                        "price_spike_in_window": price_spike, **(extra or {})},
           "calibration": probe, "rows": rows}
    save_json(f"e2_{tag}.json", res)
    return res


if __name__ == "__main__":
    ws = float(sys.argv[1]); ns = int(sys.argv[2])
    tl = float(sys.argv[3]) if len(sys.argv) > 3 else 180.0
    tag = sys.argv[4] if len(sys.argv) > 4 else f"w{ws}_n{ns}"
    spike = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    r = run(ws, ns, tl, tag, price_spike=spike)
    print("dip", r["settings"]["dip"], "K(alpha_z)", r["settings"]["K_alpha_z"])
    for row in r["rows"]:
        o = row.get("oos", {})
        print(row["controller"], row["status"], row.get("objective"), "gap",
              None if row.get("gap_pct") is None else round(row["gap_pct"], 1),
              "train_cv", row.get("train_cv_mean_min"), "oos_cv", o.get("cv_mean_min"),
              "oos_rfr", o.get("rfr_pct"), "oos_eur", o.get("energy_cost_eur_mean"))
