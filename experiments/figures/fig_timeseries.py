"""Figure 5 of the revised paper: representative-day time series of the
point-forecast and scenario-based schedules, from results/e1_main_traj.npz.

Usage: python experiments/figures/fig_timeseries.py [npz] [out.pdf]
"""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "e1_main_traj.npz")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "fig_timeseries.pdf")
d = np.load(src)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"pf": "#f47230", "sp": "#257de0"}
LAB = {"pf": "Point-forecast plan (replayed)", "sp": r"Stochastic plan ($\alpha=0.30$)"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.linewidth": 0.6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
h25 = np.arange(25); h24 = np.arange(24)
ws, we = d["window"]
fig, ax = plt.subplots(5, 1, figsize=(6.9, 8.6), sharex=True,
                       gridspec_kw={"height_ratios": [1.0, 1.5, 0.75, 1.1, 1.1], "hspace": 0.42})

def shade(a):
    a.axvspan(ws, we, color="#f2f2f2", zorder=0, lw=0)
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)

# (a) context: outdoor temperature forecast and PV forecast (separate panels would be cleaner;
# here outdoor temperature only, PV is described in the caption)
a = ax[0]; shade(a)
a.step(h24, d["T_out_forecast"], where="post", color="#555555", lw=1.4)
a.set_ylabel("Outdoor (°C)")
a.set_title("(a) Outdoor temperature forecast (point forecast; scenarios add AR(1) errors with $\\sigma^{\\mathrm{out}}=4$ °C)", loc="left", fontsize=8, color=TXT)
a.text(ws + 0.1, a.get_ylim()[1] * 0.98 if a.get_ylim()[1] > 0 else 1, "comfort window", va="top",
       ha="left", fontsize=7, color=TXT2)

# (b) indoor temperature: median and 10-90 % band over the training ensemble
a = ax[1]; shade(a)
for k in ("pf", "sp"):
    T = d[k + "_Tin"]
    lo, med, hi = np.quantile(T, [0.1, 0.5, 0.9], axis=0)
    a.fill_between(h25, lo, hi, color=C[k], alpha=0.16, lw=0)
    a.plot(h25, med, color=C[k], lw=1.6, label=LAB[k])
    a.plot(h25, T.min(axis=0), color=C[k], lw=0.8, ls=":")
a.axhline(float(d["T_min_eff"]), color=TXT, lw=0.9, ls="--")
a.text(0.3, float(d["T_min_eff"]) - 0.12, r"lower bound $Tmin_{\mathrm{eff}}=%.2f$ °C" % float(d["T_min_eff"]),
       va="top", fontsize=7, color=TXT)
a.set_ylabel("Indoor (°C)"); a.set_ylim(19, 27.8)
a.set_title("(b) Indoor temperature: median (solid), 10–90% band (shaded) and coldest scenario (dotted)", loc="left", fontsize=8, color=TXT)
a.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)

# (c) HVAC on/off as two raster rows
a = ax[2]; shade(a)
for row, k in enumerate(("sp", "pf")):
    y = d[k + "_y"]
    a.broken_barh([(t, 1) for t in h24 if y[t] == 1], (row + 0.15, 0.7), facecolors=C[k], edgecolor="white", lw=0.8)
a.set_yticks([0.5, 1.5]); a.set_yticklabels(["Stochastic", "Point forecast"])
a.set_ylim(0, 2); a.grid(False)
a.set_ylabel("HVAC on")
a.set_title("(c) First-stage HVAC schedule (shared by all scenarios)", loc="left", fontsize=8, color=TXT)

# (d) battery power, median over scenarios (positive = discharge, negative = charge)
a = ax[3]; shade(a)
for k in ("pf", "sp"):
    P = d[k + "_Pdis"] - d[k + "_Pch"]
    lo, med, hi = np.quantile(P, [0.1, 0.5, 0.9], axis=0)
    a.fill_between(np.r_[h24, 24], np.r_[lo, lo[-1]], np.r_[hi, hi[-1]], step="post", color=C[k], alpha=0.14, lw=0)
    a.step(np.r_[h24, 24], np.r_[med, med[-1]], where="post", color=C[k], lw=1.5)
a.axhline(0, color="#999999", lw=0.6)
a.set_ylabel("Power (kW)\n+ discharge")
a.set_title("(d) Battery power, median and 10–90% band over scenarios", loc="left", fontsize=8, color=TXT)

# (e) state of charge
a = ax[4]; shade(a)
for k in ("pf", "sp"):
    S = d[k + "_SoC"]
    lo, med, hi = np.quantile(S, [0.1, 0.5, 0.9], axis=0)
    a.fill_between(h25, lo, hi, color=C[k], alpha=0.16, lw=0)
    a.plot(h25, med, color=C[k], lw=1.6)
a.axhline(5.0, color=TXT, lw=0.8, ls="--")
a.text(0.3, 5.25, "end-of-day condition: SoC(24) ≥ SoC(0) = 5 kWh", fontsize=7, color=TXT)
a.axhline(1.0, color="#999999", lw=0.6, ls=":"); a.axhline(9.5, color="#999999", lw=0.6, ls=":")
a.set_ylabel("SoC (kWh)"); a.set_ylim(0, 10.4)
a.set_title("(e) Battery state of charge, median and 10–90% band", loc="left", fontsize=8, color=TXT)
a.set_xlim(0, 24); a.set_xticks(range(0, 25, 2)); a.set_xlabel("Hour of day")
fig.align_ylabels(ax)
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=130, bbox_inches="tight")
print("saved", out)
