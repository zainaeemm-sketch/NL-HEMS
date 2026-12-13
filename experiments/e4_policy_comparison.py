"""
E4 - alpha(z) versus simple discrete rules (Reviewer 2, points 1-2).

The parser is held fixed (deterministic parser on the 46 benchmark utterances)
and only the policy changes. For each utterance we compute the integer budget
K = floor(N_s * alpha) under alpha(z) and under two simple rules, for several
scenario counts, and report how often the budgets agree. Because the
scenario-based program depends on alpha only through K, two policies that give
the same K give the same schedule.

Rules:
  two-level   : medical -> 0 ; hedged (intensity <= 0.5) -> 0.30 ; else 0
  three-level : medical or guest -> 0 ; hedged or high cost emphasis -> 0.25 ;
                else 0.10
"""
import collections

import numpy as np

from experiments.common import provenance, save_json
from src.benchmark import BENCHMARK
from src.parsers import SimulatedLLMParser
from src.fuzzy import alpha_from_intent

NS = (8, 16, 32, 64)


def two_level(z):
    if int(z.get("medical_context", 0)) == 1:
        return 0.0
    return 0.30 if float(z.get("comfort_intensity", 1.0)) <= 0.5 else 0.0


def three_level(z):
    if int(z.get("medical_context", 0)) == 1 or int(z.get("guest_flag", 0)) == 1:
        return 0.0
    if float(z.get("comfort_intensity", 1.0)) <= 0.5 or z.get("cost_label") == "high":
        return 0.25
    return 0.10


def main():
    p = SimulatedLLMParser()
    items = []
    for it in BENCHMARK:
        z = p.parse(it.text).to_dict()
        a = {"alpha_z": float(alpha_from_intent(z)), "two_level": two_level(z),
             "three_level": three_level(z)}
        items.append({"id": it.sid, "axis": it.difficulty, "text": it.text,
                      "guest": z.get("guest_flag"), "medical": z.get("medical_context"),
                      "cost": z.get("cost_label"), "priority": z.get("comfort_priority"),
                      "intensity": z.get("comfort_intensity"), **a,
                      **{f"K{n}_{k}": int(np.floor(n * v)) for n in NS for k, v in a.items()}})
    summary = {}
    for n in NS:
        kz = [r[f"K{n}_alpha_z"] for r in items]
        s = {"distinct_K_alpha_z": sorted(set(kz)),
             "max_reachable_budgets": int(np.floor(n * 0.30)) + 1}
        for rule in ("two_level", "three_level"):
            kr = [r[f"K{n}_{rule}"] for r in items]
            d = [abs(a - b) for a, b in zip(kz, kr)]
            s[rule] = {"agree": int(sum(x == 0 for x in d)), "of": len(d),
                       "max_abs_diff_K": int(max(d)),
                       "diff_histogram": dict(collections.Counter(d)),
                       "distinct_K_rule": sorted(set(kr))}
        summary[f"N_s={n}"] = s
    alpha_values = collections.Counter(round(r["alpha_z"], 4) for r in items)
    res = {"experiment": "E4 policy comparison", "provenance": provenance(),
           "n_utterances": len(items), "distinct_alpha_z_values": len(alpha_values),
           "alpha_z_value_counts": {str(k): v for k, v in sorted(alpha_values.items())},
           "summary": summary, "items": items}
    save_json("e4_policy_comparison.json", res)
    return res


if __name__ == "__main__":
    r = main()
    print("distinct alpha(z) values:", r["distinct_alpha_z_values"], r["alpha_z_value_counts"])
    for k, v in r["summary"].items():
        print(k, "alpha_z K:", v["distinct_K_alpha_z"],
              "| two-level agree", v["two_level"]["agree"], "/46 max diff", v["two_level"]["max_abs_diff_K"],
              "| three-level agree", v["three_level"]["agree"], "/46 max diff", v["three_level"]["max_abs_diff_K"])
