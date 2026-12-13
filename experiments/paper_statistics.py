"""
Recomputes every statistic quoted in the revised paper from the run records in
experiments/results/ and writes results/paper_statistics.json.

Paired comparisons use the same 64 independent evaluation scenarios (seed 7):
  * 95 % percentile bootstrap interval of a mean difference (10 000 resamples,
    generator seed 0);
  * exact two-sided McNemar test on "the scenario has an in-window violation"
    (binomial test on the discordant scenarios).

Usage: python -m experiments.paper_statistics
"""
import glob
import json
import os
from math import comb

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def boot(x, n=10000, seed=0):
    """Percentile bootstrap interval of the mean; a fresh generator per call
    makes every interval independent of the order of computation."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return [float(v) for v in np.quantile(m, [0.025, 0.975])]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(oa, ob):
    """b minus a, on paired evaluation scenarios."""
    va = np.asarray(oa["viol_hours_per_scenario"], float) * 60
    vb = np.asarray(ob["viol_hours_per_scenario"], float) * 60
    ca = np.asarray(oa["energy_cost_eur_per_scenario"], float)
    cb = np.asarray(ob["energy_cost_eur_per_scenario"], float)
    fa, fb = va > 0, vb > 0
    b, c = int(np.sum(fa & ~fb)), int(np.sum(~fa & fb))
    return {"dviol_min": float((vb - va).mean()), "dviol_ci95": boot(vb - va),
            "dcost_eur": float((cb - ca).mean()), "dcost_ci95": boot(cb - ca),
            "dcost_pct": float((cb - ca).mean() / ca.mean() * 100),
            "violating_only_a": b, "violating_only_b": c, "mcnemar_p": mcnemar(b, c),
            "scenarios_b_cheaper": int(np.sum(cb < ca)), "n": int(len(ca))}


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def main():
    out = {}
    # E1
    o = load("e1_main.json")["out_of_sample"]
    out["E1"] = {"pf_vs_hard": compare(o["point_forecast"], o["hard_alpha0"]),
                 "pf_vs_alpha030": compare(o["point_forecast"], o["stochastic_alpha030"]),
                 "hard_vs_alpha030": compare(o["hard_alpha0"], o["stochastic_alpha030"]),
                 "cost_ci95": {k: boot(v["energy_cost_eur_per_scenario"]) for k, v in o.items()}}
    # E2
    out["E2"] = {}
    for f in sorted(glob.glob(os.path.join(R, "e2_*.json"))):
        d = load(os.path.basename(f))
        rows = {r["controller"]: r for r in d["rows"]}
        hard = rows["K=0"]
        p = {}
        for k, r in rows.items():
            if k == "K=0":
                continue
            p[k] = compare(hard["oos"], r["oos"])
            p[k]["U_relax_below_L_hard"] = bool(r["objective"] < hard["best_bound"])
            p[k]["margin_pct_of_L_hard"] = float((hard["best_bound"] - r["objective"]) / hard["best_bound"] * 100)
        out["E2"][d["tag"]] = p
    # E3
    out["E3"] = {}
    for f in sorted(glob.glob(os.path.join(R, "e3_D*.json"))):
        r = load(os.path.basename(f))["result"]
        c = r["controllers"]
        out["E3"][r["day"]] = {k: compare(c["point_forecast"]["oos"], c[k]["oos"])
                               for k in ("hard_K0", "relaxed_K4", "weights_only")}
    # E5
    d = load("e5_replanning.json")
    ol = np.array([x["open_loop"]["energy_cost_eur"] for x in d["days"]])
    rp = np.array([x["replanning"]["energy_cost_eur"] for x in d["days"]])
    n_lower = int(np.sum(rp < ol))
    n = len(ol)
    out["E5"] = {"dcost_eur": float((rp - ol).mean()), "dcost_ci95": boot(rp - ol),
                 "dcost_pct": float((rp - ol).mean() / ol.mean() * 100),
                 "days_cheaper": n_lower, "n_days": n,
                 "sign_test_p": min(1.0, 2 * sum(comb(n, i) for i in range(0, min(n_lower, n - n_lower) + 1)) / 2 ** n)}
    with open(os.path.join(R, "paper_statistics.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=1)[:4000])
