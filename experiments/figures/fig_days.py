"""Figure 6 of the revised paper: point forecasts of the five representative
days of experiment E3.

Usage: python experiments/figures/fig_days.py [out.pdf]
"""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from experiments.common import stress_context
from experiments.e3_multiday import DAYS
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fig_days.pdf")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "xtick.color": TXT2, "ytick.color": TXT2})
fig, ax = plt.subplots(2, 2, figsize=(6.9, 4.4), sharex=True)
ax = ax.ravel(); h = np.arange(24)
keys = [("T_out", "Outdoor temperature (°C)"), ("PV", "PV generation (kW)"),
        ("load", "Non-HVAC load (kW)"), ("price", "Purchase price (EUR/kWh)")]
ctxs = {d: stress_context(**{k: s[k] for k in ("cold", "dip", "pv_scale", "load_scale", "weekday")}) for d, s in DAYS.items()}
lab_pos = {"T_out": 15, "PV": 12.5, "load": 21, "price": 13}
for j, (a, (k, lab)) in enumerate(zip(ax, keys)):
    groups = []
    for d, c in ctxs.items():
        for g in groups:
            if np.allclose(g[1], c[k]): g[0].append(d); break
        else:
            groups.append([[d], np.asarray(c[k], float)])
    for i, (ds, y) in enumerate(groups):
        a.step(np.r_[h, 24], np.r_[y, y[-1]], where="post", color=COL[i], lw=1.5, label=", ".join(ds))
        if k != "T_out":
            x = lab_pos[k]; yv = y[int(x)]
            below = (k == "PV" and "D1" in ds)
            a.annotate(", ".join(ds), (x + 0.5, yv), xytext=(0, -4 if below else 4), textcoords="offset points",
                       fontsize=7, color=TXT, ha="center", va="top" if below else "bottom")
    if k == "T_out":
        a.legend(loc="lower center", ncol=2, frameon=False, fontsize=7, handlelength=1.5, columnspacing=1.0)
    a.axvspan(19, 23, color="#f2f2f2", zorder=0, lw=0)
    a.set_title(f"({'abcd'[j]}) {lab}", loc="left", fontsize=8, color=TXT)
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 4))
    a.margins(y=0.15)
    if k == "T_out": a.set_ylim(-4, 24.5)
for a in ax[2:]: a.set_xlabel("Hour of day")
fig.tight_layout()
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=130, bbox_inches="tight")
print("ok")
