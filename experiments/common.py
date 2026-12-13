"""
Shared helpers for the revision-2 experiments (APEN-D-26-23837).

Every experiment script imports from here so that contexts, metrics and
out-of-sample evaluation are defined once. Run scripts from the repository
root, e.g.  python -m experiments.e1_point_vs_stochastic
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from src.parsers import SimulatedLLMParser
from src.fuzzy import triangular_map, alpha_from_intent
from src.pvgis import real_milan_context
from src.scenarios import generate_scenarios, deterministic_scenario
from src.optimizer import solve_stochastic
from src.metrics import cvar_alpha

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = (19, 23)          # active comfort window used throughout the paper
SEED_TRAIN, SEED_TEST, N_TEST = 42, 7, 64


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def provenance() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=os.path.dirname(OUT_DIR)).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "src"],
                                             cwd=os.path.dirname(OUT_DIR)).decode().strip())
    except Exception:
        commit, dirty = "unknown", None
    import ortools
    return {"commit": commit, "src_modified_since_commit": dirty,
            "ortools": ortools.__version__, "python": platform.python_version(),
            "cpus": os.cpu_count(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------
def stress_context(cold: float = 4.0, dip: float = 3.0, window=WINDOW,
                   pv_scale: float = 1.0, load_scale: float = 1.0,
                   weekday: int = 2, horizon: int = 24) -> dict:
    """Representative Milan context with a colder day and an extra evening dip.

    Same construction as the paper's stress context: the base outdoor
    temperature is lowered by `cold`, and by a further `dip` over the active
    window (end hour included, as in the app). PV and base load can be scaled
    to build other representative days.
    """
    ctx = dict(real_milan_context(horizon=horizon, weekday=weekday, peak_kwp=3.0))
    T = np.asarray(ctx["T_out"], dtype=float) - float(cold)
    for t in range(window[0], min(window[1] + 1, len(T))):
        T[t] -= float(dip)
    ctx["T_out"] = T
    ctx["PV"] = np.asarray(ctx["PV"], dtype=float) * float(pv_scale)
    ctx["load"] = np.asarray(ctx["load"], dtype=float) * float(load_scale)
    return ctx


def parse(utterance: str) -> Tuple[dict, dict, float]:
    """Deterministic parser -> intent, fuzzy parameters theta, alpha(z)."""
    intent = SimulatedLLMParser().parse(utterance).to_dict()
    theta = dict(triangular_map(intent))
    return intent, theta, float(alpha_from_intent(intent))


def scaled_theta(theta: dict, wscale: float) -> dict:
    th = dict(theta)
    th["lambda_comf"] = float(th["lambda_comf"]) * wscale
    th["lambda_min"] = float(th["lambda_min"]) * wscale
    return th


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def inwin_hours(T_in: np.ndarray, thr: float, window=WINDOW) -> List[int]:
    """Violating hours per scenario: endpoint temperatures T(t+1), t in W."""
    T = np.asarray(T_in)
    return [int(np.sum(T[w][window[0] + 1: window[1] + 1] < thr - 1e-6))
            for w in range(T.shape[0])]


def gap_pct(sol: dict):
    o, b = sol.get("objective"), sol.get("best_bound")
    if o is None or b is None:
        return None
    return abs(o - b) / max(1.0, abs(o)) * 100.0


def comfort_summary(sol: dict, thr: float, window=WINDOW) -> Dict[str, Any]:
    v = inwin_hours(sol["T_in"], thr, window)
    return {"cv_mean_min": float(np.mean(v)) * 60.0,
            "cvar02_min": float(cvar_alpha(v, 0.2)) * 60.0,
            "rfr_pct": float(np.mean([x == 0 for x in v])) * 100.0,
            "viol_hours_per_scenario": v}


def evaluate_plan(theta: dict, plan: dict, scenarios: list, building: dict,
                  thr: float, time_limit_s: float = 60.0, window=WINDOW) -> Dict[str, Any]:
    """Fixed-plan replay: first-stage y and u_bat fixed, chance constraint
    disabled (alpha = 1), recourse solved jointly on `scenarios`."""
    ev = solve_stochastic(theta, scenarios, alpha=1.0, guest_window=window,
                          building=building, time_limit_s=time_limit_s,
                          fix_y=plan["y"], fix_ubat=plan["ubat"])
    out = {"status": ev.get("status"), "feasible": bool(ev.get("feasible")),
           "objective": ev.get("objective"), "best_bound": ev.get("best_bound"),
           "objective_normalized": ev.get("objective_normalized"),
           "gap_pct": gap_pct(ev)}
    if ev.get("feasible"):
        out.update(comfort_summary(ev, thr, window))
        out["energy_cost_eur_mean"] = float(np.mean(ev["energy_cost_eur"]))
        out["energy_cost_eur_per_scenario"] = [float(x) for x in ev["energy_cost_eur"]]
        out["soc_end_kwh_min"] = float(np.min(ev["SoC"][:, -1]))
        out["_sol"] = ev
    return out


def bootstrap_ci(x, stat=np.mean, n: int = 5000, seed: int = 0, level: float = 0.95):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def save_json(name: str, obj: dict) -> str:
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=1)
    return path


def save_traj(name: str, **arrays) -> str:
    path = os.path.join(OUT_DIR, name)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items() if v is not None})
    return path


def sol_brief(sol: dict) -> Dict[str, Any]:
    return {"status": sol.get("status"), "feasible": bool(sol.get("feasible")),
            "objective": sol.get("objective"), "best_bound": sol.get("best_bound"),
            "objective_normalized": sol.get("objective_normalized"),
            "gap_pct": gap_pct(sol), "wall_time_s": sol.get("wall_time_s"),
            "T_min_effective": sol.get("T_min_effective"),
            "hvac_on_hours": sol.get("hvac_on_hours"),
            "energy_cost_eur_mean": (float(np.mean(sol["energy_cost_eur"]))
                                     if sol.get("feasible") else None)}
