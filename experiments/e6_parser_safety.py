"""
E6 - Safety analysis of the archived parser predictions (Reviewer 2, point 5).

Medical flag: recall of each parser, and of the revision-2 fail-safe in which
the deterministic lexicon can raise the medical flag but the language model
cannot clear it (flag = LLM OR deterministic parser).

Comfort windows (18 benchmark items with a gold window): each parser output is
classified as
  correct  - both endpoints equal to the gold label,
  asks     - at least one endpoint missing; the clarification gate then asks
             the user (the utterance carries a time cue), so nothing is
             scheduled on a wrong window,
  silent   - a complete window that differs from the gold label: without a
             confirmation step it would reach the optimizer unchecked.
With the revision-2 confirmation step every inferred window is read back to the
user before scheduling, so no silent case reaches the optimizer unconfirmed.
"""
import collections
import csv
import os

from experiments.common import provenance, save_json

SRC = os.path.join(os.path.dirname(__file__), "data", "parser_predictions_archived.csv")
NAMES = {"Stub": "rule-based (stub)", "Simulated-LLM": "deterministic (simulated LLM)",
         "LLM (real or simulated fallback)": "real LLM"}


def _b(x):
    return 1 if str(x).strip().lower() in ("1", "1.0", "true", "yes") else 0


def _n(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def main():
    rows = list(csv.DictReader(open(SRC)))
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["parser"]][r["id"]] = r
    ids = list(by["Stub"])
    med = {}
    for p, d in by.items():
        g = [i for i in ids if _b(d[i]["gold_medical_context"])]
        neg = [i for i in ids if not _b(d[i]["gold_medical_context"])]
        med[NAMES[p]] = {"recall": f"{sum(_b(d[i]['pred_medical_context']) for i in g)}/{len(g)}",
                         "false_positives": sum(_b(d[i]["pred_medical_context"]) for i in neg),
                         "missed_ids": [i for i in g if not _b(d[i]["pred_medical_context"])]}
    llm, det = by["LLM (real or simulated fallback)"], by["Simulated-LLM"]
    g = [i for i in ids if _b(llm[i]["gold_medical_context"])]
    neg = [i for i in ids if not _b(llm[i]["gold_medical_context"])]
    fs = lambda i: max(_b(llm[i]["pred_medical_context"]), _b(det[i]["pred_medical_context"]))
    med["real LLM with fail-safe"] = {"recall": f"{sum(fs(i) for i in g)}/{len(g)}",
                                      "false_positives": sum(fs(i) for i in neg),
                                      "missed_ids": [i for i in g if not fs(i)]}

    win_ids = [i for i in ids if _n(by["Stub"][i]["gold_window_start"]) is not None]
    win = {}
    for p, d in by.items():
        cls = collections.Counter()
        detail = []
        for i in win_ids:
            gs, ge = _n(d[i]["gold_window_start"]), _n(d[i]["gold_window_end"])
            ps, pe = _n(d[i]["pred_window_start"]), _n(d[i]["pred_window_end"])
            if ps is None or pe is None:
                c = "asks"
            elif (ps, pe) == (gs, ge):
                c = "correct"
            else:
                c = "silent"
            cls[c] += 1
            if c == "silent":
                detail.append({"id": i, "text": d[i]["text"], "gold": [gs, ge], "pred": [ps, pe],
                               "max_endpoint_error_h": max(abs(ps - gs), abs(pe - ge))})
        win[NAMES[p]] = {"items": len(win_ids), **dict(cls),
                         "endpoints_correct": sum((_n(d[i]["pred_window_start"]) == _n(d[i]["gold_window_start"]))
                                                  + (_n(d[i]["pred_window_end"]) == _n(d[i]["gold_window_end"]))
                                                  for i in win_ids),
                         "silent_cases": detail}
    res = {"experiment": "E6 parser safety", "provenance": provenance(),
           "source": "archived per-utterance predictions of the language benchmark (revised paper: Tables 14-16)",
           "medical": med, "windows": win}
    save_json("e6_parser_safety.json", res)
    return res


if __name__ == "__main__":
    r = main()
    for k, v in r["medical"].items():
        print("medical", k, v)
    for k, v in r["windows"].items():
        print("window", k, {x: v.get(x, 0) for x in ("correct", "asks", "silent", "endpoints_correct")},
              [(c["id"], c["pred"], c["gold"]) for c in v["silent_cases"]])
