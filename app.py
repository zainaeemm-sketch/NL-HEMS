"""
NL-HEMS - Conversational Home Energy Management with Stochastic
          Optimization, Italian Tariff Integration, and Multi-Asset
          Coordination of HVAC, Photovoltaic, and Battery Storage.

Streamlit dashboard exposing each component of the framework:

  1. Overview            : architecture and methodological contributions
  2. Single Command      : end-to-end conversational pipeline
  3. Linguistic Benchmark: 46 utterances across 11 difficulty axes
  4. Optimization Study  : Stochastic vs. Deterministic vs. MPC + VSS
  5. Real Milan Data     : PVGIS + ARERA F1/F2/F3 + outdoor temperature
  6. Sensitivity Analysis: parameter sweeps on alpha and N_s
  7. Novel Contribution  : linguistic-to-chance-level mapping alpha(z)
"""
from __future__ import annotations
import time
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src.parsers     import StubParser, SimulatedLLMParser, LLMParser, DirectParser
from src.fuzzy       import triangular_map, crisp_map, alpha_from_intent
from src.pvgis       import real_milan_context, milan_pv_profile, arera_price_profile
from src.scenarios   import generate_scenarios, deterministic_scenario
from src.optimizer   import solve_stochastic
from src.baselines   import solve_deterministic, solve_mpc, replay_first_stage
from src.benchmark   import BENCHMARK, DIFFICULTY_NAMES, benchmark_summary
from src.metrics     import (dr_score, self_consumption_ratio,
                             comfort_violation_count, cvar_alpha,
                             robust_feasibility_rate,
                             value_of_stochastic_solution,
                             expected_value_perfect_information,
                             field_match, clarification_metrics,
                             parser_summary)


st.set_page_config(page_title="NL-HEMS",
                   layout="wide", initial_sidebar_state="expanded")

# =============================================================
# Publication-ready chart styling
# Plotly defaults (2px lines, light-blue secondary color) wash out
# when shrunk to journal column width. These overrides produce
# print-ready output that survives downscaling to ~8 cm wide.
# =============================================================
PRINT_PALETTE = [
    "#1f3864",  # deep navy        — primary series
    "#c00000",  # dark red         — secondary series
    "#2d6a4f",  # forest green     — tertiary series
    "#cc6600",  # burnt orange     — quaternary series
    "#5b2c6f",  # deep purple      — quinary series
    "#8b4513",  # saddle brown     — senary series
]
PRINT_MARKERS = ["circle", "square", "diamond", "triangle-up",
                 "triangle-down", "x"]


def style_for_print(fig, line_width: float = 3.5,
                    marker_size: int = 11,
                    show_markers: bool = True):
    """Apply publication-ready styling to a plotly figure.

    Increases line width, enlarges markers, removes the default light-
    blue secondary color, and bumps font sizes so the chart remains
    legible when shrunk to a single-column figure in IEEEtran.
    """
    fig.update_traces(
        line=dict(width=line_width),
        marker=dict(size=marker_size,
                    line=dict(width=1.2, color="white")),
        selector=dict(type="scatter")
    )
    if show_markers:
        # Force lines+markers on any line traces that started life as
        # pure lines (px.line without markers=True)
        for trace in fig.data:
            if getattr(trace, "mode", None) == "lines":
                trace.mode = "lines+markers"
    fig.update_layout(
        font=dict(size=14, family="Arial, sans-serif", color="#222"),
        title_font=dict(size=15, color="#111"),
        legend=dict(font=dict(size=13),
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="rgba(0,0,0,0.15)", borderwidth=1),
        xaxis=dict(title_font=dict(size=14), tickfont=dict(size=12),
                   showgrid=True, gridcolor="rgba(0,0,0,0.08)",
                   linecolor="#333", linewidth=1.2,
                   ticks="outside", ticklen=5),
        yaxis=dict(title_font=dict(size=14), tickfont=dict(size=12),
                   showgrid=True, gridcolor="rgba(0,0,0,0.08)",
                   linecolor="#333", linewidth=1.2,
                   ticks="outside", ticklen=5),
        plot_bgcolor="white",
        margin=dict(l=70, r=30, t=55, b=60),
    )
    return fig


# =====================================================================
# Sidebar - global controls
# =====================================================================
with st.sidebar:
    st.markdown("## NL-HEMS")
    st.caption("Conversational HEMS with stochastic optimization")

    tab = st.radio("Navigation",
                   ["1. Overview",
                    "2. Single Command",
                    "3. Linguistic Benchmark",
                    "4. Optimization Study",
                    "5. Real Milan Data",
                    "6. Sensitivity Analysis",
                    "7. alpha(z) Mapping",
                    "8. Reviewer Study",
                    "9. Converged Sweep",
                    "10. Benefit Study"],
                   index=0)

    st.divider()
    st.markdown("### Global building parameters")
    peak_kwp = st.number_input("PV peak (kWp)", 0.0, 15.0, 3.0, 0.5)
    E_bat    = st.number_input("Battery capacity (kWh)", 0.0, 30.0, 10.0, 1.0)
    P_bat    = st.number_input("Battery power (kW)", 0.0, 15.0, 5.0, 0.5)
    horizon  = st.number_input("Horizon (h)", 6, 48, 24, 6)


# =====================================================================
# Helper: shared context builder
# =====================================================================
@st.cache_data(show_spinner=False)
def _real_context(horizon, peak_kwp, weekday=2, try_live=False):
    return real_milan_context(horizon=horizon, weekday=weekday,
                              peak_kwp=peak_kwp, try_live=try_live)


def _building(E_bat=10.0, P_bat=5.0):
    return {"E_bat": E_bat, "P_bat": P_bat}


# =====================================================================
# TAB 1 - Overview
# =====================================================================
def tab_overview():
    st.title("NL-HEMS: Conversational Home Energy Management")
    st.markdown("*Stochastic coordination of HVAC, photovoltaic, and "
                "battery storage with natural-language intent parsing.*")

    # ---------- LLM API status banner ----------
    llm = LLMParser()
    status = llm.status()
    if status["client_ready"]:
        st.success(
            f"LLM API connected. "
            f"Backend: **{status['backend']}**  "
            f"Model: **{status['model']}**  "
            + (f"Base URL: `{status['base_url']}`"
               if status['base_url'] else "Base URL: default")
        )
        # Live ping so the user knows the API actually responds
        with st.expander("Test the API now"):
            if st.button("Send a test prompt"):
                test = llm.parse("Guests coming tonight, keep it warm but watch the bill.")
                t_status = llm.status()
                if t_status["last_error"]:
                    st.error(f"API call failed: {t_status['last_error']}")
                    st.info("The simulated fallback was used instead. "
                            "Common causes: invalid model name for this "
                            "proxy, expired key, network block, or the "
                            "proxy not supporting the chat-completions "
                            "schema. Verify the model name in your "
                            "VectorEngine dashboard matches LLM_MODEL.")
                else:
                    st.success(f"API responded. parser_name = `{test.parser_name}`, "
                               f"fallback = `{test.fallback}`")
                    st.json(test.to_dict())
    else:
        st.warning(
            "No LLM API key detected in Streamlit secrets, or the client "
            "failed to initialise. The 'LLM' parser transparently falls "
            "back to the in-process SimulatedLLMParser."
        )
        if status["last_error"]:
            st.error(f"Initialisation error: {status['last_error']}")
        st.markdown("""
**To enable a real LLM**, set the following in Streamlit
*Settings -> Secrets* (TOML format):

```toml
OPENAI_API_KEY  = "sk-..."
LLM_MODEL       = "gpt-4o-mini"                  # or your proxy's model name
OPENAI_BASE_URL = "https://api.vectorengine.ai/v1"  # only for non-OpenAI proxies
```

Restart the app from *Manage app -> Reboot* after changing secrets.
""")
    st.caption("Tip: when you run the *Single Command* tab, the parsed-intent "
               "JSON shows the actual `parser_name` used: "
               "`llm` = real API call succeeded, `llm-sim-fallback` = no key, "
               "`llm` with `fallback: true` = API call failed mid-request.")
    st.divider()

    st.markdown("""
This dashboard exposes each component of the NL-HEMS framework so the
end-to-end behaviour, the underlying optimization model, and the
language-understanding layer can be inspected separately.
""")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Framework capabilities")
        st.markdown("""
| Capability | Demonstrated in tab | Implementation |
|---|---|---|
| Linguistic robustness across paraphrastic, conflicting, code-switched, and adversarial inputs | **3. Linguistic Benchmark** | 46 utterances stratified across 11 difficulty axes |
| Optimization-method comparison and value of stochastic solution | **4. Optimization Study** | Stochastic CP-SAT vs. Deterministic MILP vs. MPC, with VSS computed |
| Real Italian residential operating context | **5. Real Milan Data** | PVGIS irradiance + ARERA F1/F2/F3 tariff bands + Milan climatology |
| Linguistic risk tolerance drives the chance-constraint level | **7. alpha(z) Mapping** | Novel linguistic-to-chance-level function alpha(z) |
| Parameter sensitivity and tractability characterisation | **6. Sensitivity Analysis** | Sweeps over alpha and scenario count N_s |
        """)

    with col2:
        st.subheader("Architecture")
        st.markdown("""
```
utterance u
   |  fparse         -> Stub / LLM / Simulated-LLM (with schema fallback)
   v
intent z (typed)
   |  fclar          -> ask-vs-act policy (Eq. 4)
   v
intent z'
   |  Phi(z)         -> Fuzzy / Crisp / Direct mapping (Eq. 6-8)
   v             |   alpha(z)  NOVEL linguistic -> chance level
parameters theta, alpha
   |  fscen          -> AR(1) scenario tree (Eq. 24)
   v
{omega}
   |  fopt           -> Stochastic CP-SAT or Deterministic / MPC baseline
   v
schedule x
```
""")
        st.info("Real Italian tariff and PVGIS data are loaded in tab 5; "
                "you can re-run any tab with the **Real Milan Data** context "
                "by enabling the toggle there.")


# =====================================================================
# TAB 2 - Single Command (original UX, refactored)
# =====================================================================
def tab_single():
    st.title("Single command - end-to-end pipeline")
    parser_name = st.selectbox("Parser", ["LLM (or simulated-LLM fallback)",
                                          "Stub (deterministic)",
                                          "Direct (no fuzzy, no schema)"],
                               index=0)
    map_name = st.selectbox("Mapping", ["Triangular fuzzy",
                                        "Crisp lookup"], index=0)
    enforce_hard = st.checkbox("Hard guest comfort (alpha derived from intent)",
                               value=True)
    N_s = st.slider("Scenarios N_s", 1, 32, 8)
    gate_on = st.checkbox("Apply the ask-versus-act gate before optimizing",
                          value=True,
                          help="Section 4.3: if vague, conflict or underspec "
                               "fires, the system asks one clarifying question "
                               "instead of scheduling. Uncheck only to inspect "
                               "what an ungated pipeline would have produced.")

    utterance = st.text_input("Utterance",
        value="Guests coming over tonight, keep it warm but watch the bill.")
    confirmed_window = st.text_input(
        "Confirmed comfort window (hours, e.g. 19-23)", value="",
        help="Revision 2: before a schedule is committed, the comfort window "
             "is read back to the occupant. Enter the confirmed (or "
             "corrected) hours here and run again.")

    if st.button("Run pipeline", type="primary"):
        ctx = _real_context(horizon, peak_kwp)

        # Parse
        if parser_name.startswith("LLM"):
            parser = LLMParser()
        elif parser_name.startswith("Stub"):
            parser = StubParser()
        else:
            parser = DirectParser()

        if isinstance(parser, DirectParser):
            theta = parser.parse_to_theta(utterance)
            intent_dict = {"_parser": "direct"}
        else:
            intent = parser.parse(utterance)
            intent_dict = intent.to_dict()

            if map_name.startswith("Triangular"):
                theta = triangular_map(intent_dict)
            else:
                theta = crisp_map(intent_dict)

            theta["_intent"] = intent_dict

            # ---- deterministic temporal resolution --------------------
            # Resolve common temporal expressions to hours when the parser
            # did not. The rule-based parsers already do this; an LLM
            # backend often returns no window, which would otherwise make
            # the vague predicate fire on a perfectly resolvable phrase.
            # Applying it here keeps the pipeline's behaviour independent
            # of which backend produced the intent.
            _ul = utterance.lower()
            if intent_dict.get("window_start") is None:
                for _kws, _w in ((("tonight", "evening", "dinner"), (19, 23)),
                                 (("morning",), (7, 11)),
                                 (("after work",), (18, 22)),
                                 (("afternoon",), (13, 17))):
                    if any(k in _ul for k in _kws):
                        intent_dict["window_start"], intent_dict["window_end"] = _w
                        st.caption("Temporal expression resolved "
                                   "deterministically to hours "
                                   + str(_w[0]) + "-" + str(_w[1]) + ".")
                        break

            # ---- ask-versus-act gate (Section 4.3) --------------------
            # The predicates are deterministic lexical rules, so they are
            # evaluated here for EVERY parser rather than trusting a model's
            # self-reported clarification flag. A parser that sets the flag
            # itself is honoured as well (logical OR).
            _u = utterance.lower()
            _HEDGE = ("tonight", "later", "soon", "evening", "around",
                      "before bed")
            _K_COMF = ("max comfort", "warm")
            _K_COST = ("cheapest", "lowest cost")
            _vague = (any(t in _u for t in _HEDGE)
                      and intent_dict.get("window_start") is None)
            _conflict = (any(t in _u for t in _K_COMF)
                         and any(t in _u for t in _K_COST))
            _underspec = (int(intent_dict.get("dr_flag", 0)) == 1
                          and intent_dict.get("window_start") is None)
            _self = int(intent_dict.get("clarification_needed", 0)) == 1

            # ---- window read-back (revision 2) -------------------------
            # Every comfort window that will be enforced is read back to the
            # occupant before the first schedule is committed. Confirmed
            # hours replace the parsed ones; without them the gate asks.
            _cw = re.match(r"^\s*(\d{1,2})\s*[-:to ]+\s*(\d{1,2})\s*$",
                           confirmed_window or "")
            if _cw and 0 <= int(_cw.group(1)) < int(_cw.group(2)) <= 24:
                intent_dict["window_start"] = int(_cw.group(1))
                intent_dict["window_end"] = int(_cw.group(2))
                _confirmed = True
            else:
                _confirmed = False
            _win_active = (intent_dict.get("guest_flag") == 1
                           or intent_dict.get("medical_context") == 1
                           or intent_dict.get("window_start") is not None)
            _unconfirmed = (_win_active and not _confirmed
                            and not (_vague or _conflict or _underspec or _self))

            if gate_on and (_vague or _conflict or _underspec or _self
                            or _unconfirmed):
                _fired = []
                if _vague:
                    _fired.append("vague (temporal hedge, no resolvable hour)")
                if _conflict:
                    _fired.append("conflict (maximise comfort and minimise cost)")
                if _underspec:
                    _fired.append("underspec (window required by the context)")
                if _self and not (_vague or _conflict or _underspec):
                    _fired.append("parser-reported clarification_needed")
                if _unconfirmed:
                    _fired.append("window read-back (hours not yet confirmed)")
                if _unconfirmed:
                    _ws_rb = int(intent_dict.get("window_start") or 19)
                    _we_rb = int(intent_dict.get("window_end") or 23)
                    _q = ("I will keep at least "
                          + format(float(theta.get("T_min", 0.0)), ".1f")
                          + " C from " + str(_ws_rb) + ":00 to " + str(_we_rb)
                          + ":00. Is that right? Enter the hours in "
                          "'Confirmed comfort window' (or correct them) and "
                          "run again.")
                elif _vague:
                    _q = ("Which hours would you like kept comfortable "
                          "(for example 19:00 to 23:00)?")
                elif _conflict:
                    _q = ("Should I prioritise keeping it warm, or keeping the "
                          "bill down, if the two conflict?")
                else:
                    _q = ("Could you specify the missing detail for this "
                          "request?")
                st.warning("**Clarification required - not scheduled.**  The "
                           "ask-versus-act policy of Section 4.3 fired, so the "
                           "pipeline asks one question instead of committing "
                           "a schedule.")
                st.write("Predicate(s) fired: " + "; ".join(_fired))
                st.info("Question to the occupant: " + str(_q))
                st.caption("Parsed intent below. Answer the question, or "
                           "untick the gate to inspect what an ungated "
                           "pipeline would have produced.")
                st.json(intent_dict)
                return

        alpha = alpha_from_intent(intent_dict) if enforce_hard else 1.0

        # Scenarios
        scens = generate_scenarios(ctx, N_s=N_s, seed=42)

        # Comfort window: activate for guest, medical, and any request
        # with an explicit comfort window, so the chance constraint fires.
        gw = None
        _ws = int(intent_dict.get("window_start") or 19)
        _we = int(intent_dict.get("window_end")   or 23)
        if (intent_dict.get("guest_flag") == 1
                or intent_dict.get("medical_context") == 1
                or intent_dict.get("window_start")):
            gw = (_ws, _we)

        with st.spinner("Solving stochastic CP-SAT..."):
            t0 = time.time()
            sol = solve_stochastic(theta=theta, scenarios=scens, alpha=alpha,
                                   guest_window=gw,
                                   building=_building(E_bat, P_bat),
                                   time_limit_s=20)
            sol["elapsed_s"] = time.time() - t0

        st.subheader("Parsed intent / parameters")
        c1, c2 = st.columns(2)
        with c1:
            st.json(intent_dict)
        with c2:
            st.json({k: (round(v, 3) if isinstance(v, float) else v)
                     for k, v in theta.items() if not k.startswith("_")})
            st.metric("alpha (chance level)", f"{alpha:.3f}",
                      help="Derived from the linguistic intent via alpha_from_intent")
            if gw is None:
                st.error("Active comfort window: NONE -- the chance "
                         "constraint is NOT enforced for this utterance.")
            else:
                st.success("Active comfort window: hours "
                           + str(gw[0]) + "-" + str(gw[1])
                           + "  ->  chance constraint enforced here")

        st.subheader("Schedule")
        if not sol["feasible"]:
            st.error(f"Infeasible: {sol['status']}")
            return

        df = pd.DataFrame({
            "hour": np.arange(horizon),
            "HVAC y": sol["y"],
            "Battery mode (1=charge)": sol["ubat"],
            "T_in mean": sol["T_in"].mean(axis=0)[1:],
            "Price (EUR/kWh)": ctx["price"],
        })
        fig_t = px.line(df, x="hour", y="T_in mean",
                        labels={"hour": "Hour (h)",
                                "T_in mean": "Indoor temperature T_in (\u00b0C)"},
                        title="Indoor temperature trajectory (scenario mean)",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_t)
        fig_t.add_hline(y=theta["T_min"], line_dash="dot",
                        line_color="firebrick",
                        annotation_text=f"T_min = {theta['T_min']:.1f} \u00b0C")
        st.plotly_chart(fig_t, use_container_width=True)

        df_ctrl = df.melt(id_vars="hour",
                          value_vars=["HVAC y", "Battery mode (1=charge)"],
                          var_name="Signal", value_name="State")
        fig_c = px.bar(df_ctrl, x="hour", y="State", color="Signal",
                       barmode="group",
                       labels={"hour": "Hour (h)",
                               "State": "Control state y(t), u_bat(t) (\u2014)"},
                       title="HVAC and battery control schedule",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_c)
        st.plotly_chart(fig_c, use_container_width=True)
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.subheader("Indicators")
        cv = [comfort_violation_count(sol["T_in"][w], theta["T_min"])
              for w in range(sol["N_scenarios"])]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Objective", f"{sol['objective']:.0f}")
        m2.metric("Mean comfort violation (h)",
                  f"{np.mean(cv):.2f}")
        m3.metric(f"CVaR_{alpha:.2f} (h)",
                  f"{cvar_alpha(cv, max(alpha, 0.1)):.2f}")
        m4.metric("Solve time (s)", f"{sol['elapsed_s']:.2f}")


# =====================================================================
# TAB 3 - Expanded Benchmark
# =====================================================================
def tab_benchmark():
    st.title("Linguistic benchmark")
    st.markdown("46 utterances stratified across 11 difficulty axes.")

    summary = pd.DataFrame(benchmark_summary())
    fig_dist = px.bar(summary, x="name", y="n",
                      labels={"name": "Difficulty axis",
                              "n": "Number of utterances (\u2014)"},
                      title="Benchmark composition by difficulty axis",
                    color_discrete_sequence=PRINT_PALETTE)
    style_for_print(fig_dist)
    fig_dist.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig_dist, use_container_width=True)

    parsers = {
        "Stub":          StubParser(),
        "Simulated-LLM": SimulatedLLMParser(),
        "LLM (real or simulated fallback)": LLMParser(),
    }

    # Show LLM status prominently on this tab too, so users don't have
    # to switch to Overview to find out their key isn't wired up.
    _bench_llm = parsers["LLM (real or simulated fallback)"]
    _bench_status = _bench_llm.status()
    if _bench_status["client_ready"]:
        st.success(
            f"\u2705 Real LLM ready \u2014 backend "
            f"**{_bench_status['backend']}**, model "
            f"**{_bench_status['model']}**"
            + (f", base URL `{_bench_status['base_url']}`"
               if _bench_status['base_url'] else "")
        )
    else:
        st.warning(
            "\u26A0\uFE0F  Real LLM client **not configured**. The "
            "\"LLM (real or simulated fallback)\" row in the results "
            "will be the simulated parser silently impersonating the "
            "real one. Set `OPENAI_API_KEY` (and optionally "
            "`OPENAI_BASE_URL`, `LLM_MODEL`) in Streamlit secrets and "
            "reload."
            + (f"\n\nInitialisation error: `{_bench_status['last_error']}`"
               if _bench_status['last_error'] else "")
        )

    chosen = st.multiselect("Parsers to evaluate",
                            list(parsers.keys()),
                            default=list(parsers.keys()))

    diff_filter = st.multiselect("Restrict to difficulty axes",
                                 list(DIFFICULTY_NAMES.keys()),
                                 default=list(DIFFICULTY_NAMES.keys()))

    if st.button("Run language-layer benchmark", type="primary"):
        rows = []
        total_items = sum(1 for it in BENCHMARK
                          if it.difficulty in diff_filter)
        prog = st.progress(0.0, text="Starting...")
        done = 0
        for parser_name in chosen:
            parser = parsers[parser_name]
            recs = []
            pred_clar, gold_clar = [], []
            for item in BENCHMARK:
                if item.difficulty not in diff_filter:
                    continue
                prog.progress(done / max(1, total_items * len(chosen)),
                              text=f"[{parser_name}] {item.sid}: "
                                   f"{item.text[:60]}...")
                _obj = parser.parse(item.text)
                pred = _obj.to_dict()
                fm = field_match(pred, item.gold)
                guest_match = int(pred.get("guest_flag") == item.gold.get("guest_flag"))
                CAT5 = ("guest_flag", "comfort_label", "cost_label",
                        "dr_label", "medical_context")
                rec = {
                    "parser":     parser_name,
                    "id":         item.sid,
                    "difficulty": DIFFICULTY_NAMES[item.difficulty],
                    "text":       item.text,
                    "field_f1":   fm["f1"],
                    "guest_match": guest_match,
                    "fallback":   1 if pred.get("fallback") else 0,
                    "parser_name_reported": pred.get("parser_name"),
                    "schema_violations": "; ".join(
                        getattr(_obj, "schema_violations", []) or []),
                    "schema_valid": int(not (getattr(_obj, "schema_violations", []) or [])),
                    "pred_json": json.dumps(pred, sort_keys=True, default=str),
                    "gold_json": json.dumps(item.gold, sort_keys=True, default=str),
                }
                # per-field predicted/gold/match for the five scored categoricals
                for f_ in CAT5:
                    rec["pred_" + f_] = pred.get(f_)
                    rec["gold_" + f_] = item.gold.get(f_)
                    rec["match_" + f_] = (None if item.gold.get(f_) is None
                                          else int(pred.get(f_) == item.gold.get(f_)))
                # time-window and numeric risk cues, scored SEPARATELY because
                # they are not part of the five-field F1 reported in the paper
                for f_ in ("window_start", "window_end"):
                    rec["pred_" + f_] = pred.get(f_)
                    rec["gold_" + f_] = item.gold.get(f_)
                    rec["match_" + f_] = (None if item.gold.get(f_) is None
                                          else int(pred.get(f_) == item.gold.get(f_)))
                _gw_fields = [rec["match_window_start"], rec["match_window_end"]]
                _gw_scored = [x for x in _gw_fields if x is not None]
                rec["window_acc"] = (float(np.mean(_gw_scored)) if _gw_scored else None)
                for f_ in ("comfort_priority", "comfort_intensity", "dr_priority"):
                    rec["pred_" + f_] = pred.get(f_)
                    gv = item.gold.get(f_)
                    rec["gold_" + f_] = gv
                    rec["abserr_" + f_] = (None if gv is None or pred.get(f_) is None
                                           else abs(float(pred.get(f_)) - float(gv)))
                recs.append(rec)
                pred_clar.append(int(pred.get("clarification_needed") or 0))
                gold_clar.append(int(item.needs_clarification or 0))
                done += 1

            clar = clarification_metrics(pred_clar, gold_clar)
            for r in recs:
                r["clar_f1"] = clar["clar_f1"]
            rows.extend(recs)
        prog.progress(1.0, text="Done")

        df = pd.DataFrame(rows)
        st.subheader("Per-utterance results")
        st.dataframe(df, hide_index=True, use_container_width=True)

        # ---- evidence archive -------------------------------------------
        cfg_rows = []
        for pname in chosen:
            p = parsers[pname]
            stt = p.status() if hasattr(p, "status") else {}
            cfg_rows.append({
                "run_ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "parser": pname,
                "class": type(p).__name__,
                "backend": stt.get("backend"),
                "client_ready": stt.get("client_ready"),
                "model": stt.get("model"),
                "base_url": stt.get("base_url"),
                "last_error": str(stt.get("last_error"))[:300],
                "system_prompt": (getattr(p, "SYSTEM_PROMPT", None)
                                  or getattr(p, "_system_prompt", None)),
                "n_utterances": int((df.parser == pname).sum()),
                "fallback_rate_pct": float(df.loc[df.parser == pname,
                                                  "fallback"].mean() * 100.0),
                "schema_valid_pct": float(df.loc[df.parser == pname,
                                                 "schema_valid"].mean() * 100.0),
                "scored_fields": "guest_flag,comfort_label,cost_label,"
                                 "dr_label,medical_context",
            })
        df_cfg = pd.DataFrame(cfg_rows)
        st.subheader("Parser run configuration")
        st.dataframe(df_cfg, hide_index=True, use_container_width=True)
        c_a, c_b = st.columns(2)
        with c_a:
            st.download_button("Download parser_predictions.csv",
                               df.to_csv(index=False).encode("utf-8"),
                               file_name="parser_predictions.csv",
                               mime="text/csv", key="dl_pred")
        with c_b:
            st.download_button("Download parser_run_config.csv",
                               df_cfg.to_csv(index=False).encode("utf-8"),
                               file_name="parser_run_config.csv",
                               mime="text/csv", key="dl_pcfg")

        st.subheader("Separately scored: time window and numeric risk cues")
        _extra = (df.groupby("parser")
                    .agg(window_acc=("window_acc", "mean"),
                         mae_comfort_priority=("abserr_comfort_priority", "mean"),
                         mae_comfort_intensity=("abserr_comfort_intensity", "mean"),
                         mae_dr_priority=("abserr_dr_priority", "mean"))
                    .round(3))
        st.dataframe(_extra)
        st.caption("These fields are NOT part of the five-field F1 reported in "
                   "the paper; they are scored here separately, as window and "
                   "numeric cues are a distinct capability claim.")

        st.subheader("Parser-level summary")
        agg = (df.groupby("parser").agg(
                    field_f1=("field_f1", "mean"),
                    guest_acc=("guest_match", "mean"),
                    fallback=("fallback", "mean"),
                    clar_f1=("clar_f1", "first"),
                    n=("id", "count"))
                 .round(3))
        agg["guest_acc"]  *= 100
        agg["fallback"]   *= 100
        st.dataframe(agg)

        # Loud warning if the "real LLM" parser ran but fell back to
        # simulated on every single call. The numbers in this case are
        # NOT real LLM numbers; they are simulated-parser numbers.
        llm_row = agg.index[agg.index.str.contains("LLM \\(real")]
        if len(llm_row) > 0 and agg.loc[llm_row[0], "fallback"] >= 99:
            last_err = _bench_status.get("last_error") or \
                       getattr(_bench_llm, "_last_error", None) or \
                       "no error captured \u2014 see Streamlit logs"
            st.error(
                "\U0001F6A8 **Every real-LLM call fell back to the "
                "simulated parser** (fallback rate "
                f"{agg.loc[llm_row[0], 'fallback']:.0f}%). The numbers "
                "in the \"LLM (real or simulated fallback)\" row are "
                "the simulated parser, not the real LLM. Diagnose "
                "before using them in the paper.\n\n"
                f"Last captured error: `{last_err}`"
            )
        elif len(llm_row) > 0 and agg.loc[llm_row[0], "fallback"] > 0:
            st.warning(
                f"\u26A0\uFE0F  Real-LLM partial fallback: "
                f"{agg.loc[llm_row[0], 'fallback']:.0f}% of calls fell "
                "back to the simulated parser. Reported numbers are a "
                "mix of real and simulated."
            )

        st.subheader("Per-difficulty breakdown")
        per_diff = (df.groupby(["parser", "difficulty"])
                      .agg(field_f1=("field_f1", "mean"),
                           n=("id", "count"))
                      .reset_index())
        fig = px.bar(per_diff, x="difficulty", y="field_f1",
                     color="parser", barmode="group",
                     labels={"difficulty": "Difficulty axis",
                             "field_f1": "Field-level F1 score (\u2014)",
                             "parser": "Parser"},
                     title="Field-level F1 by difficulty axis",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig)
        fig.update_layout(yaxis_range=[0, 1.05], xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# TAB 4 - Baseline comparison + VSS
# =====================================================================
def tab_baselines():
    st.title("Optimization study: Stochastic vs. Deterministic vs. MPC")
    st.markdown("""
For a fixed user intent, three controllers are solved on the same
operating context:

  - **Stochastic** : two-stage CP-SAT over N_s scenarios with chance-constrained comfort
  - **Deterministic** : single-point-forecast MILP
  - **MPC** : receding-horizon deterministic re-solve at each hour

The **Value of Stochastic Solution (VSS)** quantifies the cost gap
that the stochastic formulation closes relative to fixing first-stage
decisions from the deterministic point-forecast problem.
""")

    utterance = st.text_input("Utterance",
        value="Guests staying late, keep it warm but watch the bill.")

    N_s = st.slider("Stochastic scenarios N_s", 4, 24, 8)
    alpha = st.slider("alpha (chance level)", 0.0, 0.5, 0.2, 0.05)

    if st.button("Run all three optimizers", type="primary"):
        ctx = _real_context(horizon, peak_kwp)

        parser = SimulatedLLMParser()
        intent = parser.parse(utterance).to_dict()
        theta  = triangular_map(intent)
        gw = None
        _ws = int(intent.get("window_start") or 19)
        _we = int(intent.get("window_end")   or 23)
        if (intent.get("guest_flag") == 1
                or intent.get("medical_context") == 1
                or intent.get("window_start")):
            gw = (_ws, _we)

        scens = generate_scenarios(ctx, N_s=N_s, seed=42)

        with st.spinner("Solving stochastic..."):
            t0 = time.time()
            sol_s = solve_stochastic(theta, scens, alpha=alpha,
                                     guest_window=gw,
                                     building=_building(E_bat, P_bat))
            t_s = time.time() - t0

        with st.spinner("Solving deterministic..."):
            t0 = time.time()
            sol_d = solve_deterministic(theta, ctx, guest_window=gw,
                                        building=_building(E_bat, P_bat))
            t_d = time.time() - t0

        with st.spinner("Running MPC (12h receding)..."):
            t0 = time.time()
            sol_m = solve_mpc(theta, ctx, guest_window=gw,
                              building=_building(E_bat, P_bat),
                              receding_horizon=12)
            t_m = time.time() - t0

        # Proper VSS computation: take the deterministic plan's
        # first-stage decisions (y, u_bat) and re-evaluate them on the
        # stochastic scenario set. The resulting expected cost is the
        # quantity to subtract from the stochastic optimum.
        if sol_d["feasible"]:
            with st.spinner("Evaluating deterministic plan on stochastic scenarios (for VSS)..."):
                sol_d_eval = solve_stochastic(
                    theta=theta, scenarios=scens, alpha=alpha,
                    guest_window=gw,
                    building=_building(E_bat, P_bat),
                    fix_y=sol_d["y"], fix_ubat=sol_d["ubat"],
                    time_limit_s=15)
        else:
            sol_d_eval = {"feasible": False, "objective": None}

        # Proper VSS: E[cost(det_plan)] - SP_opt. Positive => stochastic wins.
        if sol_s["feasible"] and sol_d_eval["feasible"]:
            vss = value_of_stochastic_solution(
                sol_s["objective"], sol_d_eval["objective"])
        else:
            vss = None

        c1, c2, c3 = st.columns(3)
        c1.metric("Stochastic objective",
                  f"{sol_s['objective']:.0f}" if sol_s["feasible"] else "infeasible",
                  delta=f"{t_s:.1f} s")
        c2.metric("Deterministic objective",
                  f"{sol_d['objective']:.0f}" if sol_d["feasible"] else "infeasible",
                  delta=f"{t_d:.1f} s")
        c3.metric("MPC feasibility",
                  "feasible" if sol_m["feasible"] else "broke",
                  delta=f"{t_m:.1f} s")

        st.subheader("Value of Stochastic Solution")
        if vss is not None:
            colA, colB, colC = st.columns(3)
            colA.metric("Stochastic objective",
                        f"{sol_s['objective']:.0f}")
            colB.metric("Det. plan eval'd on scenarios",
                        f"{sol_d_eval['objective']:.0f}")
            colC.metric("VSS", f"{vss:.0f}",
                        delta="positive = stochastic wins" if vss > 0
                              else "non-positive = stochastic ties det")
            if vss > 0:
                st.success(
                    f"VSS = {vss:.1f}. "
                    "The stochastic formulation strictly reduces the expected "
                    "cost relative to applying the deterministic plan on the "
                    "same scenario set.")
            else:
                st.info(
                    f"VSS = {vss:.1f}. "
                    "On this instance the stochastic optimum coincides with "
                    "the deterministic plan when evaluated against the "
                    "scenario set. Increase N_s, sigma, or alpha to surface "
                    "the gap.")
        else:
            st.warning("VSS not computable (one of the problems was infeasible)")

        # ================================================================
        # FULL TABLE III METRICS — computes the six per-controller numbers
        # plus EVPI that the paper's Table III requires.
        # Skipped if the stochastic baseline itself is infeasible, since
        # every metric in Table III is defined relative to it.
        # ================================================================
        if not sol_s.get("feasible"):
            st.error("Stochastic problem infeasible \u2014 Table III "
                     "metrics cannot be computed. Adjust theta or "
                     "scenarios and retry.")
        else:
            st.subheader("Table III metrics (full controller comparison)")

            # 1) For each controller, get T_in trajectories on the stochastic
            #    scenario set. Stochastic already has them; Deterministic was
            #    replayed above (sol_d_eval); MPC needs the same replay.
            if sol_m.get("feasible"):
                with st.spinner("Replaying MPC plan on stochastic scenarios..."):
                    sol_m_eval = solve_stochastic(
                        theta=theta, scenarios=scens, alpha=alpha,
                        guest_window=gw,
                        building=_building(E_bat, P_bat),
                        fix_y=sol_m["y"], fix_ubat=sol_m["ubat"],
                        time_limit_s=15)
            else:
                sol_m_eval = {"feasible": False}

            # 2) Wait-and-see solves for EVPI: solve the stochastic program
            #    one scenario at a time with no fix; the average optimum is
            #    the expected wait-and-see cost.
            with st.spinner(f"Computing EVPI ({N_s} wait-and-see solves)..."):
                ws_objectives = []
                for w in range(N_s):
                    sol_w = solve_stochastic(
                        theta=theta, scenarios=[scens[w]], alpha=alpha,
                        guest_window=gw,
                        building=_building(E_bat, P_bat),
                        time_limit_s=15)
                    if sol_w.get("feasible"):
                        ws_objectives.append(sol_w["objective"])
                ws_avg = float(np.mean(ws_objectives)) if ws_objectives else None

            evpi = (expected_value_perfect_information(sol_s["objective"], ws_avg)
                    if (ws_avg is not None and sol_s.get("feasible")) else None)

            # 3) Per-controller metrics
            T_min = float(theta["T_min"])
            d_vec = np.asarray(ctx.get("d", np.zeros(len(ctx["T_out"]))), dtype=int)

            controllers = [
                ("Stochastic",     sol_s,      sol_s,      t_s),
                ("Deterministic",  sol_d_eval, sol_d,      t_d),
                ("MPC ($H_r=12$)", sol_m_eval, sol_m,      t_m),
            ]

            metrics_rows = []
            for label, sol_eval, sol_orig, t_solve in controllers:
                if not sol_eval.get("feasible") or not sol_orig.get("feasible"):
                    metrics_rows.append({
                        "Method":         label,
                        "Objective":      "infeasible",
                        "Mean CV (min)":  "---",
                        "CVaR_0.2 (min)": "---",
                        "DR comp. (%)":   "---",
                        "RFR (%)":        "---",
                        "Solve time (s)": f"{t_solve:.1f}",
                    })
                    continue

                T_in_arr   = sol_eval["T_in"]  # (N_scen, H+1)
                vio_hours  = [comfort_violation_count(T_in_arr[w], T_min)
                              for w in range(T_in_arr.shape[0])]
                mean_cv    = float(np.mean(vio_hours)) * 60.0   # h -> min
                cvar_cv    = cvar_alpha(vio_hours, 0.2) * 60.0  # h -> min
                n_clean    = sum(1 for v in vio_hours if v == 0)
                rfr_pct    = 100.0 * n_clean / max(1, len(vio_hours))
                y_used     = np.asarray(sol_orig["y"], dtype=int)
                dr_comp    = 100.0 * dr_score(y_used, d_vec)

                metrics_rows.append({
                    "Method":         label,
                    "Objective":      f"{sol_eval['objective']:.0f}",
                    "Mean CV (min)":  f"{mean_cv:.1f}",
                    "CVaR_0.2 (min)": f"{cvar_cv:.1f}",
                    "DR comp. (%)":   f"{dr_comp:.1f}",
                    "RFR (%)":        f"{rfr_pct:.1f}",
                    "Solve time (s)": f"{t_solve:.1f}",
                })

            df_t3 = pd.DataFrame(metrics_rows)
            st.dataframe(df_t3, hide_index=True, use_container_width=True)

            cA, cB = st.columns(2)
            cA.metric("VSS", f"{vss:.1f}" if vss is not None else "n/a",
                      help="Value of Stochastic Solution")
            cB.metric("EVPI", f"{evpi:.1f}" if evpi is not None else "n/a",
                      help="Expected Value of Perfect Information")

            # CSV export — paste this into chat to get the Table III LaTeX
            csv_bytes = df_t3.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Table III data as CSV",
                csv_bytes,
                file_name="table3_optimization_comparison.csv",
                mime="text/csv",
                help="Send this CSV (and the VSS/EVPI numbers above) to fill Table III in the manuscript."
            )

            # Show VSS / EVPI as plain text for easy copy-paste
            st.code(f"VSS  = {vss:.1f}\nEVPI = {evpi:.1f}" if (vss is not None and evpi is not None)
                    else f"VSS  = {vss}\nEVPI = {evpi}",
                    language=None)

        # Indoor temperature comparison
        st.subheader("Indoor temperature trajectories")
        rows = []
        for label, sol in [("Stochastic mean", sol_s),
                           ("Deterministic", sol_d),
                           ("MPC", sol_m)]:
            if not sol.get("feasible"):
                continue
            T = sol["T_in"].mean(axis=0)
            rows.extend([{"hour": t, "T_in (C)": T[t], "method": label}
                         for t in range(len(T))])
        if rows:
            dft = pd.DataFrame(rows)
            fig = px.line(dft, x="hour", y="T_in (C)", color="method",
                          labels={"hour": "Hour (h)",
                                  "T_in (C)": "Indoor temperature T_in (\u00b0C)",
                                  "method": "Controller"},
                          title="Indoor temperature trajectories \u2014 three controllers",
                    color_discrete_sequence=PRINT_PALETTE)
            style_for_print(fig)
            fig.add_hline(y=theta["T_min"], line_dash="dot",
                          line_color="firebrick",
                          annotation_text=f"T_min = {theta['T_min']:.1f} \u00b0C")
            st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# TAB 5 - Real Milan Data (PVGIS + ARERA)
# =====================================================================
def tab_realdata():
    st.title("Real Milan data: PVGIS + ARERA F1/F2/F3 tariff + residential load")
    st.markdown("""
This tab grounds the case study in **real Italian residential operating
conditions for Milan**, replacing the synthetic profiles common in
HEMS prototypes:

  - **PV generation**: PVGIS hourly product for lat 45.464, lon 9.190
  - **Electricity price**: ARERA residential F1/F2/F3 bands
  - **Outdoor temperature**: Milan climatology
  - **Non-HVAC base load**: representative Italian residential consumption
    shape with characteristic morning and evening peaks, calibrated to
    typical family daily consumption (~8 kWh/day, excluding HVAC and EV)
  - **DR events**: 19h-20h evening peak (typical Italian residential)

If the deployment environment allows outbound HTTPS, you can try a
live PVGIS fetch; otherwise the bundled cached profile is used.
""")
    weekday = st.selectbox("Day type", ["Weekday (Mon-Fri)", "Saturday", "Sunday"],
                           index=0)
    weekday_idx = {"Weekday (Mon-Fri)": 2, "Saturday": 5, "Sunday": 6}[weekday]
    try_live = st.checkbox("Try live PVGIS fetch", value=False)

    ctx = real_milan_context(horizon=horizon, weekday=weekday_idx,
                             peak_kwp=peak_kwp, try_live=try_live)

    # Defensive sizing: use the smallest common length so DataFrame
    # construction never fails on a length mismatch.
    arrays = {
        "T_out (C)":        np.asarray(ctx["T_out"]).ravel(),
        "Price (EUR/kWh)":  np.asarray(ctx["price"]).ravel(),
        "PV (kW)":          np.asarray(ctx["PV"]).ravel(),
        "Load (kW)":        np.asarray(ctx["load"]).ravel(),
        "DR event":         np.asarray(ctx["d"]).ravel(),
    }
    H = min(int(horizon), *(len(a) for a in arrays.values()))
    arrays = {k: v[:H] for k, v in arrays.items()}

    st.caption(f"Data source: {ctx['source']}")
    df = pd.DataFrame({
        "hour":  np.arange(H),
        **arrays,
    })

    # Headline indicators
    daily_load_kwh = float(arrays["Load (kW)"].sum())
    daily_pv_kwh   = float(arrays["PV (kW)"].sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Daily non-HVAC load",       f"{daily_load_kwh:.2f} kWh")
    m2.metric("Daily PV generation",       f"{daily_pv_kwh:.2f} kWh")
    m3.metric("PV / load ratio",
              f"{daily_pv_kwh / max(1e-6, daily_load_kwh):.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig_T = px.line(df, x="hour", y="T_out (C)",
                        labels={"hour": "Hour (h)",
                                "T_out (C)": "Outdoor temperature T_out (\u00b0C)"},
                        title="Milan outdoor temperature",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_T)
        st.plotly_chart(fig_T, use_container_width=True)

        fig_p = px.bar(df, x="hour", y="Price (EUR/kWh)",
                       labels={"hour": "Hour (h)",
                               "Price (EUR/kWh)": "Electricity price p(t) (EUR/kWh)"},
                       title="ARERA F1/F2/F3 residential tariff",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_p)
        st.plotly_chart(fig_p, use_container_width=True)
    with c2:
        fig_pv = px.area(df, x="hour", y="PV (kW)",
                         labels={"hour": "Hour (h)",
                                 "PV (kW)": "PV generation P^PV(t) (kW)"},
                         title="PVGIS hourly PV generation (Milan)",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_pv)
        st.plotly_chart(fig_pv, use_container_width=True)

        fig_ld = px.line(df, x="hour", y="Load (kW)",
                         labels={"hour": "Hour (h)",
                                 "Load (kW)": "Non-HVAC base load P^load(t) (kW)"},
                         title="Italian residential consumption profile",
                    color_discrete_sequence=PRINT_PALETTE)
        style_for_print(fig_ld)
        st.plotly_chart(fig_ld, use_container_width=True)
    st.dataframe(df, hide_index=True, use_container_width=True)


# =====================================================================
# TAB 6 - Sensitivity sweep
# =====================================================================
def tab_sensitivity():
    st.title("Sensitivity sweep")
    st.markdown("""
Justify the optimization choices by showing how outcomes move with
the key parameters. The sweep below uses a fixed utterance and
varies the **chance level alpha** and **scenario count N_s**.
""")

    utterance = st.text_input("Utterance",
        value="Keep us warm for guests, but help during peak hours.")
    alphas = st.multiselect("alpha values",
                            [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
                            default=[0.0, 0.1, 0.2, 0.3])
    N_list = st.multiselect("N_s values", [4, 6, 8, 12, 16, 24, 32],
                            default=[4, 8, 16, 24, 32])
    n_seeds = st.select_slider("Scenario draws per cell (seeds)",
                               options=[1, 2, 3], value=1, key="sw_seeds",
                               help="Repeated draws quantify seed variability. "
                                    "Start with 1 to size the run, then raise it.")
    sweep_budget = st.slider("Solver budget per solve (s)", 10, 300, 30, 10,
                             key="sw_budget",
                             help="Each cell is solved to this limit. Raw "
                                  "objectives are not comparable across N_s "
                                  "because the integer scenario weights sum "
                                  "differently; use objective_normalized.")
    tmin_override = st.slider("T_min for the sweep (°C)",
                              min_value=20.0, max_value=23.0,
                              value=22.0, step=0.5,
                              help="Higher T_min makes the chance "
                                   "constraint actually bind, so the "
                                   "violation plot becomes informative. "
                                   "Reviewers expect a non-trivial "
                                   "violation–vs–α curve.")

    if st.button("Run sweep", type="primary"):
        ctx = _real_context(horizon, peak_kwp)
        intent = SimulatedLLMParser().parse(utterance).to_dict()
        theta  = triangular_map(intent)
        theta["T_min"] = float(tmin_override)
        gw = None
        _ws = int(intent.get("window_start") or 19)
        _we = int(intent.get("window_end")   or 23)
        if (intent.get("guest_flag") == 1
                or intent.get("medical_context") == 1
                or intent.get("window_start")):
            gw = (_ws, _we)

        rows = []
        prog = st.progress(0.0)
        status_box = st.empty()
        live_box = st.empty()
        _t_start = time.time()
        seeds = [42, 43, 44][:int(n_seeds)]
        total = len(alphas) * len(N_list) * len(seeds)
        k = 0
        _ts = time.strftime("%Y-%m-%d %H:%M:%S")
        for a in alphas:
            for N in N_list:
                for sd in seeds:
                    scens = generate_scenarios(ctx, N_s=N, seed=sd)
                    t0 = time.time()
                    sol = solve_stochastic(theta, scens, alpha=a,
                                           guest_window=gw,
                                           building=_building(E_bat, P_bat),
                                           time_limit_s=sweep_budget)
                    wall = time.time() - t0
                    thr = sol.get("T_min_effective", theta["T_min"])
                    if sol.get("feasible"):
                        T = np.asarray(sol["T_in"])
                        lo = (gw[0] + 1) if gw else 1
                        hi = (gw[1] + 1) if gw else T.shape[1]
                        cv = [int(np.sum(T[w][lo:hi] < float(thr) - 1e-6))
                              for w in range(T.shape[0])]
                    else:
                        cv = []
                    o = sol.get("objective"); b = sol.get("best_bound")
                    rows.append({
                        "alpha": a, "N_s": N, "seed": sd,
                        "K": int(np.floor(N * a)),
                        "alpha_effective": float(np.floor(N * a)) / N,
                        "feasible": sol.get("feasible"),
                        "status": sol.get("status"),
                        "proved_infeasible": bool(sol.get("proved_infeasible")),
                        "objective_raw": o,
                        "objective_normalized": sol.get("objective_normalized"),
                        "best_bound": b,
                        "gap_pct": (abs(o - b) / max(1.0, abs(o)) * 100.0)
                                   if (o not in (None, 0) and b is not None) else None,
                        "prob_weight_total": sol.get("prob_weight_total"),
                        "T_min_enforced": thr,
                        "wall_s": wall,
                        "budget_req_s": float(sweep_budget),
                        "mean_CV_inwin_min": float(np.mean(cv)) * 60.0 if cv else None,
                        "max_CV_inwin_min": float(np.max(cv)) * 60.0 if cv else None,
                        "rfr_pct": (100.0 * float(np.mean([c == 0 for c in cv]))
                                    if cv else None),
                        "run_ts": _ts,
                    })
                    k += 1
                    prog.progress(k / total)
                    # Persist after EVERY cell so a dropped session keeps
                    # whatever finished, and show progress with an ETA.
                    st.session_state["sw_rows"] = list(rows)
                    _el = time.time() - _t_start
                    _eta = _el / max(1, k) * (total - k)
                    status_box.info("cell " + str(k) + "/" + str(total)
                                    + "  |  alpha=" + str(a) + " N_s=" + str(N)
                                    + " seed=" + str(sd)
                                    + "  |  elapsed " + str(int(_el // 60)) + "m"
                                    + "  |  est. remaining "
                                    + str(int(_eta // 60)) + "m")
                    live_box.dataframe(pd.DataFrame(rows).tail(8),
                                       hide_index=True, use_container_width=True)
        prog.empty(); status_box.success("Sweep finished: " + str(k) + " cells.")

    # ---- results render OUTSIDE the button block, from session_state ----
    rows = st.session_state.get("sw_rows")
    if rows:
        df = pd.DataFrame(rows)
        st.subheader("Sweep results (" + str(len(df)) + " cells)")
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download sweep_results.csv",
                           df.to_csv(index=False).encode("utf-8"),
                           file_name="sweep_results.csv", mime="text/csv",
                           key="dl_sweep")
        if not df.empty:
            dfm = (df.groupby(["alpha", "N_s"], as_index=False)
                     .agg({"objective_normalized": "mean",
                           "mean_CV_inwin_min": "mean",
                           "rfr_pct": "mean",
                           "wall_s": "mean",
                           "gap_pct": "mean"}))
            fig1 = px.line(dfm, x="alpha", y="objective_normalized", color="N_s",
                           markers=True,
                           labels={"alpha": "Chance level \u03b1 (\u2014)",
                                   "objective_normalized":
                                       "Normalized objective (\u2014)",
                                   "N_s": "Scenarios N_s (\u2014)"},
                           title="Normalized objective vs chance level \u03b1 "
                                 "(mean of 3 seeds)",
                    color_discrete_sequence=PRINT_PALETTE)
            style_for_print(fig1)
            fig2 = px.line(dfm, x="alpha", y="mean_CV_inwin_min", color="N_s",
                           markers=True,
                           labels={"alpha": "Chance level \u03b1 (\u2014)",
                                   "mean_CV_inwin_min":
                                       "Mean in-window violation (min)",
                                   "N_s": "Scenarios N_s (\u2014)"},
                           title="In-window comfort violation vs chance level "
                                 "\u03b1 (mean of 3 seeds)",
                    color_discrete_sequence=PRINT_PALETTE)
            style_for_print(fig2)
            fig3 = px.line(dfm, x="N_s", y="wall_s", color="alpha",
                           markers=True,
                           labels={"N_s": "Number of scenarios N_s (\u2014)",
                                   "wall_s": "Solve time (s)",
                                   "alpha": "Chance level \u03b1 (\u2014)"},
                           title="CP-SAT solve time vs scenario count",
                    color_discrete_sequence=PRINT_PALETTE)
            style_for_print(fig3)
            st.plotly_chart(fig1, use_container_width=True)
            st.plotly_chart(fig2, use_container_width=True)
            st.plotly_chart(fig3, use_container_width=True)


# =====================================================================
# TAB 7 - Novelty: alpha(z)
# =====================================================================
def tab_novelty():
    st.title("Linguistic-to-chance-level mapping  alpha(z)")
    st.markdown("""
Standard chance-constrained programming treats **alpha** as a fixed
analyst-chosen hyperparameter. In this framework alpha is derived from
the user's linguistic intent: insistent utterances and medical
contexts push alpha towards 0 (deterministic hard constraint);
hedged utterances expand the violation budget.

Below, three utterances of varying linguistic intensity feed through
the parser, the fuzzy mapping, and `alpha_from_intent`. The downstream
indoor-temperature trajectories under the same weather realization
show how a single sentence change reshapes the schedule.
""")
    examples = st.multiselect("Pick examples",
        [
         "My elderly mother is staying, keep it warm no matter what.",
         "Guests coming over tonight, keep it warm but watch the bill.",
         "Try to keep it warm-ish if you can.",
         "Newborn in the house, must stay warm tonight.",
        ],
        default=[
         "My elderly mother is staying, keep it warm no matter what.",
         "Guests coming over tonight, keep it warm but watch the bill.",
         "Try to keep it warm-ish if you can.",
        ])

    if st.button("Run alpha(z) demo", type="primary"):
        ctx = _real_context(horizon, peak_kwp)
        rows = []
        traj = []
        parser = SimulatedLLMParser()
        for u in examples:
            intent = parser.parse(u).to_dict()
            theta  = triangular_map(intent)
            alpha  = alpha_from_intent(intent)
            gw = None
            if intent.get("guest_flag") == 1 or intent.get("medical_context") == 1:
                ws = intent.get("window_start") or 19
                we = intent.get("window_end") or 23
                gw = (int(ws), int(we))
            scens = generate_scenarios(ctx, N_s=6, seed=42)
            sol = solve_stochastic(theta, scens, alpha=alpha,
                                   guest_window=gw,
                                   building=_building(E_bat, P_bat),
                                   time_limit_s=15)
            rows.append({
                "utterance": u,
                "comfort_intensity": intent.get("comfort_intensity"),
                "medical_context":   intent.get("medical_context"),
                "alpha": round(alpha, 3),
                "T_min": theta["T_min"],
                "feasible": sol["feasible"],
                "mean_CV (h)": (float(np.mean([
                    comfort_violation_count(sol["T_in"][w], theta["T_min"])
                    for w in range(sol["N_scenarios"])])) if sol["feasible"]
                    else None),
            })
            if sol.get("feasible"):
                T = sol["T_in"].mean(axis=0)
                traj.extend([{"hour": t, "T_in": T[t],
                              "utterance": u[:40] + "..."} for t in range(len(T))])

        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     use_container_width=True)
        if traj:
            dft = pd.DataFrame(traj)
            fig = px.line(dft, x="hour", y="T_in", color="utterance",
                          labels={"hour": "Hour (h)",
                                  "T_in": "Indoor temperature T_in (\u00b0C)",
                                  "utterance": "Utterance"},
                          title="Indoor temperature under varying linguistic intensity",
                    color_discrete_sequence=PRINT_PALETTE)
            style_for_print(fig)
            st.plotly_chart(fig, use_container_width=True)



# =====================================================================
# Tab Reviewer
# =====================================================================
def tab_reviewer():
    import traceback
    st.title("Reviewer study: Deterministic vs. Stochastic + alpha-ablation")
    st.markdown("In-app, no MPC. Comfort measured **in-window**. Lower **HVAC "
                "capacity** until keeping the window warm in every scenario "
                "becomes costly -- that is when alpha binds.")

    utterance = st.text_input("Utterance",
        value="Guests staying late, keep it warm but watch the bill.")
    c1, c2 = st.columns(2)
    with c1:
        N_s   = st.slider("Scenarios N_s", 4, 40, 12)
        alpha = st.slider("alpha(z) (with-case)", 0.0, 0.5, 0.3, 0.05)
        tlim  = st.slider("Solver budget per solve (s)", 30, 600, 180, 30)
    with c2:
        cold     = st.slider("Base cold shift (deg C)", 0, 12, 4)
        win_dip  = st.slider("Guest-window EXTRA cold dip (deg C)", 0, 12, 6)
        spread   = st.slider("Scenario spread sigma_Tout (deg C)", 1.0, 6.0, 3.0, 0.5)
    hvac = st.slider("HVAC thermal power kappa (kW)", 0.8, 3.0, 1.5, 0.1,
                     help="Default is 3.0. Lower it to make comfort hard to hold during the cold window.")
    run = st.button("Run reviewer study", type="primary")

    if run:
        st.session_state.pop("rev", None); st.session_state.pop("rev_err", None)
        try:
            ctx = dict(_real_context(horizon, peak_kwp))
            intent = SimulatedLLMParser().parse(utterance).to_dict()
            theta  = triangular_map(intent)
            gw = None
            _ws = int(intent.get("window_start") or 19)
            _we = int(intent.get("window_end")   or 23)
            if (intent.get("guest_flag") == 1
                    or intent.get("medical_context") == 1
                    or intent.get("window_start")):
                gw = (_ws, _we)
            Tout = np.asarray(ctx["T_out"], dtype=float) - float(cold)
            if gw is not None:
                for t in range(gw[0], min(gw[1] + 1, len(Tout))):
                    Tout[t] -= float(win_dip)
            ctx["T_out"] = Tout.tolist()

            scens = generate_scenarios(ctx, N_s=N_s, sigma_Tout=spread, seed=42)
            bld   = {"E_bat": E_bat, "P_bat": P_bat, "kappa": float(hvac)}   # <-- reduced HVAC
            T_min = float(theta["T_min"]); d_vec = np.asarray(ctx.get("d", np.zeros(len(ctx["T_out"]))), dtype=int)

            with st.spinner("Deterministic baseline..."):
                t0=time.time(); sol_d = solve_deterministic(theta, ctx, guest_window=gw, building=bld); t_d=time.time()-t0
            dy, du = sol_d.get("y"), sol_d.get("ubat")
            with st.spinner("Stochastic alpha=0 (warm-started by deterministic)..."):
                t0=time.time(); sol_h = solve_stochastic(theta, scens, alpha=0.0, guest_window=gw,
                    building=bld, time_limit_s=tlim, hint_y=dy, hint_ubat=du); t_h=time.time()-t0
            with st.spinner("Stochastic alpha=alpha(z) (warm-started by alpha=0)..."):
                t0=time.time(); sol_s = solve_stochastic(theta, scens, alpha=alpha, guest_window=gw,
                    building=bld, time_limit_s=tlim, hint_y=sol_h.get("y"), hint_ubat=sol_h.get("ubat")); t_s=time.time()-t0
            with st.spinner("Replaying deterministic plan (for VSS)..."):
                # Joint replay of the committed EV plan on the SAME ensemble,
                # with the chance constraint DISABLED (alpha=1.0): the plan is
                # being evaluated, not re-optimized. Re-imposing a chance
                # constraint here would make the replay infeasible whenever the
                # EV plan violates it, which is not what the VSS requires.
                sol_d_eval = (solve_stochastic(theta=theta, scenarios=scens, alpha=1.0,
                                guest_window=gw, building=bld,
                                fix_y=dy, fix_ubat=du, time_limit_s=tlim)
                              if sol_d.get("feasible") else
                              {"feasible": False, "objective": None, "best_bound": None,
                               "status": "not attempted"})
            vss = (value_of_stochastic_solution(sol_s["objective"], sol_d_eval["objective"])
                   if (sol_s.get("feasible") and sol_d_eval.get("feasible")) else None)
            # Certified interval: L_EV - U_SP <= VSS <= U_EV - L_SP
            _Lev, _Uev = sol_d_eval.get("best_bound"), sol_d_eval.get("objective")
            _Lsp, _Usp = sol_s.get("best_bound"), sol_s.get("objective")
            if (all(v is not None for v in (_Lev, _Uev, _Lsp, _Usp))
                    and sol_d_eval.get("feasible") and sol_s.get("feasible")):
                vss_iv = {"certified": True, "lower": _Lev - _Usp, "upper": _Uev - _Lsp,
                          "replay_status": sol_d_eval.get("status"),
                          "sp_status": sol_s.get("status")}
            else:
                vss_iv = {"certified": False, "lower": None, "upper": None,
                          "replay_status": sol_d_eval.get("status"),
                          "sp_status": sol_s.get("status")}

            def gap(sol):
                o=sol.get("objective"); b=sol.get("best_bound")
                if o in (None,0) or b is None: return None
                return abs(o-b)/max(1.0, abs(o))*100.0
            T_min_eff = sol_h.get("T_min_effective", T_min) or T_min
            def inwin(T_row, thr=None):
                th = float(T_min_eff if thr is None else thr)
                if gw is None: return int(np.sum(np.asarray(T_row)[1:] < th - 1e-6))
                return int(np.sum(np.asarray(T_row)[gw[0]+1: gw[1]+1] < th - 1e-6))
            def row(label, sol_eval, sol_orig, t_solve):
                if not sol_eval.get("feasible") or not sol_orig.get("feasible"):
                    return {"Method":label,"Objective":"infeasible","In-win CV (min)":"---",
                            "In-win CVaR_0.2 (min)":"---","In-win RFR (%)":"---",
                            "Solve time (s)":f"{t_solve:.1f}","Gap (%)":"---"}
                T=sol_eval["T_in"]; vio=[inwin(T[w]) for w in range(T.shape[0])]
                nclean=sum(1 for v in vio if v==0); g=gap(sol_orig)
                return {"Method":label,"Objective":f"{sol_eval['objective']:.0f}",
                        "In-win CV (min)":f"{np.mean(vio)*60.0:.1f}",
                        "In-win CVaR_0.2 (min)":f"{cvar_alpha(vio,0.2)*60.0:.1f}",
                        "In-win RFR (%)":f"{100.0*nclean/max(1,len(vio)):.1f}",
                        "Solve time (s)":f"{t_solve:.1f}",
                        "Gap (%)":("opt" if sol_orig.get("optimal") else (f"{g:.1f}" if g is not None else "---"))}

            # Configuration snapshot taken at Run time. Slider positions can
            # be changed after a run while the app still displays the previous
            # output, so the provenance record must be captured here.
            run_cfg = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "utterance": utterance,
                "N_s": int(N_s),
                "alpha_manual": float(alpha),
                "K": int(np.floor(N_s * float(alpha))),
                "base_cold_shift_C": float(cold),
                "window_dip_C": float(win_dip),
                "sigma_Tout": float(spread),
                "hvac_kappa_kW": float(hvac),
                "solver_budget_s": float(tlim),
                "scenario_seed": 42,
                "guest_window": str(gw),
                "T_min_theta": float(T_min),
                "T_min_enforced": float(T_min_eff),
                "status_det": sol_d.get("status"),
                "status_hard": sol_h.get("status"),
                "status_stoch": sol_s.get("status"),
                "status_replay": sol_d_eval.get("status"),
                "obj_stoch": sol_s.get("objective"),
                "bound_stoch": sol_s.get("best_bound"),
                "obj_replay_EV": sol_d_eval.get("objective"),
                "bound_replay_EV": sol_d_eval.get("best_bound"),
                "obj_hard_alpha0": sol_h.get("objective"),
                "bound_hard_alpha0": sol_h.get("best_bound"),
                "vss_lower": vss_iv.get("lower"),
                "vss_upper": vss_iv.get("upper"),
                "vss_certified": vss_iv.get("certified"),
                "prob_weight_total": sol_s.get("prob_weight_total"),
            }
            df_cfg = pd.DataFrame([run_cfg])

            df_t3 = pd.DataFrame([row("Stochastic", sol_s, sol_s, t_s),
                                  row("Deterministic", sol_d_eval, sol_d, t_d)])
            df_ab = pd.DataFrame([row("Without chance constraint (alpha=0)",     sol_h, sol_h, t_h),
                                  row("With chance constraint (alpha=alpha(z))", sol_s, sol_s, t_s)])
            delta = (sol_h["objective"]-sol_s["objective"]
                     if (sol_s.get("feasible") and sol_h.get("feasible")) else None)
            for _df in (df_t3, df_ab):
                _df["N_s"] = int(N_s)
                _df["alpha_manual"] = float(alpha)
                _df["kappa_kW"] = float(hvac)
                _df["cold_shift_C"] = float(cold)
                _df["window_dip_C"] = float(win_dip)
                _df["sigma_Tout"] = float(spread)
                _df["budget_s"] = float(tlim)
                _df["T_min_enforced"] = float(T_min_eff)
                _df["run_ts"] = run_cfg["timestamp"]
            st.session_state["rev"]={"t3":df_t3,"ab":df_ab,"vss":vss,"delta":delta,
                                     "cfg":df_cfg,
                                     "vss_iv":vss_iv,"T_min_eff":T_min_eff,
                                     "statuses":{"det":sol_d.get("status"),
                                                 "hard":sol_h.get("status"),
                                                 "stoch":sol_s.get("status"),
                                                 "replay":sol_d_eval.get("status")}}
        except Exception:
            st.session_state["rev_err"]=traceback.format_exc()

    if st.session_state.get("rev_err"):
        st.error("The run raised an exception:"); st.code(st.session_state["rev_err"])
    R=st.session_state.get("rev")
    if R:
        st.subheader("Table III (no MPC) -- comfort in-window")
        st.dataframe(R["t3"], hide_index=True, use_container_width=True)
        st.metric("VSS (difference of returned objectives)",
                  f"{R['vss']:.0f}" if R["vss"] is not None else "n/a")
        _iv = R.get("vss_iv") or {}
        if _iv.get("certified"):
            st.success("Certified VSS interval: ["
                       + format(_iv["lower"]/1e9, ".3f") + ", "
                       + format(_iv["upper"]/1e9, ".3f") + "] x10^9"
                       + ("  -- strictly positive, so the VSS is certified positive"
                          if _iv["lower"] > 0 else
                          "  -- straddles zero, so the sign of the VSS is NOT certified"))
        else:
            st.warning("VSS interval not certified: replay or stochastic solve "
                       "lacked bounds. replay status="
                       + str(_iv.get("replay_status")) + ", SP status="
                       + str(_iv.get("sp_status")))
        if R.get("statuses"):
            st.caption("Solver statuses: " + str(R["statuses"])
                       + "  |  enforced T_min = " + format(float(R.get("T_min_eff", 0)), ".2f") + " C")
        st.download_button("Download table3_no_mpc.csv", R["t3"].to_csv(index=False).encode(),
                           file_name="table3_no_mpc.csv", key="dl_t3")
        st.subheader("Alpha-ablation -- comfort in-window")
        st.dataframe(R["ab"], hide_index=True, use_container_width=True)
        if R["delta"] is not None:
            st.metric("Cost saved by allowing bounded risk (without - with)", f"{R['delta']:.0f}")
        st.download_button("Download alpha_ablation.csv", R["ab"].to_csv(index=False).encode(),
                           file_name="alpha_ablation.csv", key="dl_ab")
        if R.get("cfg") is not None:
            st.subheader("Run configuration (captured at Run time)")
            st.dataframe(R["cfg"].T.rename(columns={0: "value"}),
                         use_container_width=True)
            st.download_button("Download run_config.csv",
                               R["cfg"].to_csv(index=False).encode(),
                               file_name="run_config.csv", key="dl_cfg")
              
# =====================================================================
# Router
# =====================================================================
def tab_converged_sweep():
    import traceback, io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st.title("Converged sensitivity sweep (warm-started)")
    st.markdown("Warm-started, stress-context sweep so the three panels "
                "converge. Grid: alpha in {0, 0.2}, N_s in {4, 8, 16, 32}.")

    utterance = st.text_input("Utterance",
        value="Keep us warm for guests, but help during peak hours.", key="cs_utt")
    c1, c2 = st.columns(2)
    with c1:
        budget = st.slider("Solver budget per solve (s)", 15, 90, 30, 5, key="cs_b")
        cold   = st.slider("Base cold shift (deg C)", 0, 12, 4, key="cs_cold")
        spread = st.slider("Scenario spread sigma_Tout", 1.0, 6.0, 2.5, 0.5, key="cs_sp")
    with c2:
        dip  = st.slider("Window cold dip (deg C)", 0, 12, 6, key="cs_dip")
        hvac = st.slider("HVAC kappa (kW)", 0.8, 3.0, 2.5, 0.1, key="cs_hv")

    ALPHAS = [0.0, 0.2]
    NLIST  = [4, 8, 16, 32]
    NAVY = "#1F3A93"; RED = "#C0182B"

    if st.button("Run converged sweep", type="primary", key="cs_go"):
        try:
            ctx = dict(_real_context(horizon, peak_kwp))
            intent = SimulatedLLMParser().parse(utterance).to_dict()
            theta  = triangular_map(intent)
            gw = None
            if intent.get("guest_flag") == 1:
                gw = (int(intent.get("window_start") or 19),
                      int(intent.get("window_end")   or 23))
            Tout = np.asarray(ctx["T_out"], dtype=float) - float(cold)
            if gw is not None:
                for t in range(gw[0], min(gw[1] + 1, len(Tout))):
                    Tout[t] -= float(dip)
            ctx["T_out"] = Tout.tolist()
            bld   = {**_building(E_bat, P_bat), "kappa": float(hvac)}
            T_min = float(theta["T_min"])

            def inwin(T_row):
                if gw is None:
                    return int(np.sum(np.asarray(T_row)[1:] < T_min - 1e-6))
                return int(np.sum(np.asarray(T_row)[gw[0] + 1: gw[1] + 1] < T_min - 1e-6))

            def gap(sol):
                o = sol.get("objective"); b = sol.get("best_bound")
                if o in (None, 0) or b is None:
                    return None
                return abs(o - b) / max(1.0, abs(o)) * 100.0

            rows = []; prog = st.progress(0.0); total = len(NLIST) * len(ALPHAS); k = 0
            for N in NLIST:
                scens = generate_scenarios(ctx, N_s=N, sigma_Tout=spread, seed=42)
                sol_d = solve_deterministic(theta, ctx, guest_window=gw, building=bld)
                prev_y, prev_u = sol_d.get("y"), sol_d.get("ubat")
                for a in ALPHAS:
                    t0 = time.time()
                    sol = solve_stochastic(theta, scens, alpha=a, guest_window=gw,
                                           building=bld, time_limit_s=budget,
                                           hint_y=prev_y, hint_ubat=prev_u)
                    dt = time.time() - t0
                    if sol.get("feasible"):
                        prev_y, prev_u = sol.get("y"), sol.get("ubat")
                        T = np.asarray(sol["T_in"])
                        vio = [inwin(T[w]) for w in range(T.shape[0])]
                        rows.append({"alpha": a, "N_s": N, "objective": sol["objective"],
                                     "solve_s": dt, "gap_pct": gap(sol),
                                     "mean_cv_min": float(np.mean(vio)) * 60.0,
                                     "cvar_min": cvar_alpha(vio, 0.2) * 60.0})
                    else:
                        rows.append({"alpha": a, "N_s": N, "objective": None, "solve_s": dt,
                                     "gap_pct": None, "mean_cv_min": None, "cvar_min": None})
                    k += 1; prog.progress(k / total)
            prog.empty()
            st.session_state["cs_df"] = pd.DataFrame(rows)
            st.session_state.pop("cs_err", None)
        except Exception:
            st.session_state["cs_err"] = traceback.format_exc()

    if st.session_state.get("cs_err"):
        st.error("Run failed:"); st.code(st.session_state["cs_err"])
    df = st.session_state.get("cs_df")
    if df is not None and not df.empty:
        st.subheader("Sweep results")
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download sweep_converged.csv",
                           df.to_csv(index=False).encode("utf-8"),
                           file_name="sweep_converged.csv", mime="text/csv", key="cs_dl")

        d = df.dropna(subset=["objective"])

        def figdl(fig, name, key):
            st.pyplot(fig)
            buf = io.BytesIO(); fig.savefig(buf, format="pdf", bbox_inches="tight"); buf.seek(0)
            st.download_button("Download " + name, buf, file_name=name,
                               mime="application/pdf", key=key)
            plt.close(fig)

        figA, axA = plt.subplots(figsize=(6.4, 4.2))
        for a, c in [(0.0, NAVY), (0.2, RED)]:
            s = d[d.alpha == a].sort_values("N_s")
            axA.plot(s.N_s, s.objective / 1e9, "-o", color=c, lw=2.4, ms=8, label="alpha=" + str(a))
        axA.set_xlabel("Scenario count N_s", fontweight="bold")
        axA.set_ylabel("Objective (x10^9)", fontweight="bold")
        axA.set_xticks(NLIST); axA.legend(); axA.grid(alpha=0.3); figA.tight_layout()
        figdl(figA, "fig4a_objective.pdf", "cs_fa")

        figB, axB = plt.subplots(figsize=(6.4, 4.2))
        for a, c in [(0.0, NAVY), (0.2, RED)]:
            s = d[d.alpha == a].sort_values("N_s")
            axB.plot(s.N_s, s.mean_cv_min, "-o", color=c, lw=2.4, ms=8, label="alpha=" + str(a))
        axB.set_xlabel("Scenario count N_s", fontweight="bold")
        axB.set_ylabel("In-window violation (min)", fontweight="bold")
        axB.set_xticks(NLIST); axB.legend(); axB.grid(alpha=0.3); figB.tight_layout()
        figdl(figB, "fig4b_violation.pdf", "cs_fb")

        figC, axC = plt.subplots(figsize=(6.4, 4.2))
        for a, c in [(0.0, NAVY), (0.2, RED)]:
            s = d[d.alpha == a].sort_values("N_s")
            axC.plot(s.N_s, s.solve_s, "-o", color=c, lw=2.4, ms=8, label="alpha=" + str(a))
        axC.set_xlabel("Scenario count N_s", fontweight="bold")
        axC.set_ylabel("Solve time (s)", fontweight="bold")
        axC.set_xticks(NLIST); axC.legend(); axC.grid(alpha=0.3); figC.tight_layout()
        figdl(figC, "fig4c_solvetime.pdf", "cs_fc")


def tab_benefit_study():
    import traceback
    st.title("Benefit study v2 (per-utterance calibration)")
    st.markdown(
        "Two stages. **Stage 1** finds, for each utterance, the harshest cold "
        "dip at which the hard bound ($\\alpha=0$) is still feasible - the "
        "regime where the chance constraint can actually bind. **Stage 2** runs "
        "the four controllers there with a long budget, records the solver's "
        "best bound, and tests whether any cost difference is larger than the "
        "optimality gap. Run one utterance at a time; results accumulate.")

    UTTS = {
        "Medical": "My elderly mother is staying with us tonight, keep it warm.",
        "Guest":   "Guests are coming over this evening, keep it warm.",
        "Hedged":  "Try to keep it warm this evening if it isn't too expensive.",
    }
    which = st.selectbox("Utterance to run", list(UTTS.keys()), key="b2_w")
    utext = st.text_input("Text", UTTS[which], key="b2_t_" + which)

    _iv = SimulatedLLMParser().parse(utext).to_dict()
    _th = triangular_map(_iv)
    _az = float(alpha_from_intent(_iv))
    _med = int(_iv.get("medical_context", 0))
    _gst = int(_iv.get("guest_flag", 0))
    st.info("Parsed now -> alpha(z)=" + format(_az, ".3f")
            + "  |  T_min=" + format(float(_th["T_min"]), ".1f") + " C"
            + "  |  medical=" + str(_med) + "  guest=" + str(_gst)
            + "  |  K(32)=" + str(int(np.floor(_az * 32)))
            + " K(16)=" + str(int(np.floor(_az * 16)))
            + "  |  lambda_min=" + format(float(_th["lambda_min"]), ".1f")
            + " vs lambda_cost=" + format(float(_th.get("lambda_cost", 0.0)), ".1f")
            + " (before scaling)")
    if which == "Guest" and _gst != 1:
        st.error("This text does not parse as a guest utterance - check the box above.")
    if which != "Medical" and _med == 1:
        st.error("This text parses as MEDICAL but you selected " + which
                 + " - the text box is showing the wrong utterance.")

    c1, c2, c3 = st.columns(3)
    with c1:
        cal_budget = st.slider("Stage-1 budget per probe (s)", 5, 30, 10, 5, key="b2_cb")
        budget = st.slider("Stage-2 budget per solve (s)", 60, 900, 180, 60, key="b2_b")
    with c2:
        dip_max = st.slider("Max dip to probe (deg C)", 4, 16, 12, key="b2_dm")
        cold = st.slider("Base cold shift (deg C)", 0, 12, 4, key="b2_c")
    with c3:
        spread = st.slider("Scenario spread sigma_Tout", 1.0, 6.0, 4.0, 0.5, key="b2_s")
        hvac = st.slider("HVAC kappa (kW)", 0.8, 3.0, 2.2, 0.1, key="b2_h")
    wscale = st.select_slider(
        "Comfort-penalty scale (multiplies lambda_comf and lambda_min)",
        options=[1.0, 0.5, 0.2, 0.1, 0.05, 0.0], value=1.0, key="b2_ws",
        help="At 1.0 the objective penalizes comfort violations 6-15x more "
             "than the cost they save, so the chance constraint never binds. "
             "Lower values make the chance constraint the primary comfort "
             "mechanism. Use 0.1 for the diagnostic test.")
    N_s = st.select_slider("Training scenarios N_s", options=[8, 16, 24, 32],
                           value=32, key="b2_ns",
                           help="Smaller N_s makes the cardinality constraint "
                                "tractable, so CP-SAT can close the gap and the "
                                "comparison becomes certifiable.")
    N_test, seed_test = 64, 7
    gw = (19, 23)

    def build_ctx(dip):
        ctx = dict(_real_context(horizon, peak_kwp))
        T = np.asarray(ctx["T_out"], dtype=float) - float(cold)
        for t in range(gw[0], min(gw[1] + 1, len(T))):
            T[t] -= float(dip)
        ctx["T_out"] = T.tolist()
        return ctx

    if st.button("Run " + which, type="primary", key="b2_go"):
        try:
            _prev = st.session_state.get("b2_rows", [])
            st.session_state["b2_rows"] = [r for r in _prev if r["utterance"] != which]
            intent = SimulatedLLMParser().parse(utext).to_dict()
            theta = dict(triangular_map(intent))
            theta["lambda_comf"] = float(theta["lambda_comf"]) * float(wscale)
            theta["lambda_min"] = float(theta["lambda_min"]) * float(wscale)
            T_min = float(theta["T_min"])
            a_z = float(alpha_from_intent(intent))
            medical = int(intent.get("medical_context", 0)) == 1
            hedged = float(intent.get("comfort_intensity", 1.0)) <= 0.5
            two_level = 0.0 if medical else (0.3 if hedged else 0.0)
            bld = {**_building(E_bat, P_bat), "kappa": float(hvac)}

            def inwin(T_rows, thr=None):
                # Score against the integer-rounded bound the model actually
                # enforced (T_min_effective), not the raw float, so a
                # schedule satisfying the constraint is never counted as
                # violating it.
                T = np.asarray(T_rows)
                th = float(T_min if thr is None else thr)
                return [int(np.sum(T[w][gw[0] + 1: gw[1] + 1] < th - 1e-6))
                        for w in range(T.shape[0])]

            # ---- Stage 1: harshest dip at which alpha=0 is still feasible ----
            st.write("**Stage 1** - probing for the binding regime...")
            p1 = st.progress(0.0)
            dips = list(range(int(dip_max), -1, -1))
            chosen, probe_rows = None, []
            for i, d in enumerate(dips):
                ctxd = build_ctx(d)
                sc = generate_scenarios(ctxd, N_s=N_s, sigma_Tout=spread, seed=42)
                s0 = solve_stochastic(theta, sc, alpha=0.0, guest_window=gw,
                                      building=bld, time_limit_s=cal_budget)
                ok = bool(s0.get("feasible"))
                probe_rows.append({"dip": d, "alpha0_feasible": ok})
                p1.progress((i + 1) / len(dips))
                if ok:
                    chosen = d
                    break
            p1.empty()
            if chosen is None:
                st.error("alpha=0 is infeasible at every probed dip, including 0. "
                         "Lower the base cold shift or raise HVAC kappa.")
                st.session_state["b2_probe_" + which] = probe_rows
                return
            st.info("Calibrated dip for **" + which + "**: " + str(chosen) +
                    " deg C (harshest dip with alpha=0 feasible).")

            # ---- Stage 2: four controllers at the calibrated dip ----
            ctxd = build_ctx(chosen)
            train = generate_scenarios(ctxd, N_s=N_s, sigma_Tout=spread, seed=42)
            test = generate_scenarios(ctxd, N_s=N_test, sigma_Tout=spread, seed=seed_test)
            # Derive the comparison levels FROM N_s so that every
            # controller has a DISTINCT integer budget K = floor(N_s*alpha).
            # Using alpha = K/N_s reproduces exactly that K. Levels that
            # collapse to the same K solve an identical program and cannot
            # be compared, so they are merged rather than double-counted.
            Kz = int(np.floor(N_s * a_z))
            Kset = sorted({0, Kz,
                           int(round(N_s * 0.125)),
                           int(round(N_s * 0.25))})
            Kset = [k for k in Kset if 0 <= k < N_s]
            ctrls = []
            for k in Kset:
                lab = "K=" + str(k) + " (alpha=" + format(k / N_s, ".3f") + ")"
                if k == Kz:
                    lab += " = alpha(z)"
                ctrls.append((lab, k / N_s))
            det = solve_deterministic(theta, ctxd, guest_window=gw, building=bld)
            prev_y, prev_u = det.get("y"), det.get("ubat")
            rows = []
            p2 = st.progress(0.0)
            for j, (cname, a) in enumerate(ctrls):
                t0 = time.time()
                sol = solve_stochastic(theta, train, alpha=a, guest_window=gw,
                                       building=bld, time_limit_s=budget,
                                       hint_y=prev_y, hint_ubat=prev_u)
                dt = time.time() - t0
                row = {"utterance": which, "dip": chosen, "controller": cname,
                       "status": sol.get("status"),
                       "proved_infeasible": bool(sol.get("proved_infeasible")),
                       "obj_norm": sol.get("objective_normalized"),
                       "T_min_eff": sol.get("T_min_effective"),
                       "N_s": int(N_s), "w_scale": float(wscale),
                       "budget_req_s": int(budget),
                       "run_ts": time.strftime("%H:%M:%S"),
                       "lambda_min_eff": float(theta["lambda_min"]),
                       "lambda_cost": float(theta.get("lambda_cost", 0.0)),
                       "alpha": a, "K": int(np.floor(a * N_s)),
                       "feasible": bool(sol.get("feasible")), "solve_s": dt,
                       "obj_in": None, "best_bound": None, "gap_pct": None,
                       "viol_in_mean_min": None, "cost_oos": None,
                       "viol_oos_mean_min": None, "cvar_oos_min": None,
                       "rfr_oos_pct": None}
                if sol.get("feasible"):
                    prev_y, prev_u = sol.get("y"), sol.get("ubat")
                    o = sol["objective"]; b = sol.get("best_bound")
                    _thr = sol.get("T_min_effective", T_min)
                    vin = inwin(sol["T_in"], _thr)
                    row.update({"obj_in": o, "best_bound": b,
                                "gap_pct": (abs(o - b) / max(1.0, abs(o)) * 100.0)
                                if b is not None else None,
                                "viol_in_mean_min": float(np.mean(vin)) * 60.0})
                    ev = solve_stochastic(theta, test, alpha=1.0, guest_window=gw,
                                          building=bld, time_limit_s=20,
                                          fix_y=sol["y"], fix_ubat=sol["ubat"])
                    if ev.get("feasible"):
                        vo = inwin(ev["T_in"], ev.get("T_min_effective", _thr))
                        row.update({"cost_oos": ev["objective"],
                                    "viol_oos_mean_min": float(np.mean(vo)) * 60.0,
                                    "cvar_oos_min": cvar_alpha(vo, 0.2) * 60.0,
                                    "rfr_oos_pct": float(np.mean([v == 0 for v in vo])) * 100.0})
                rows.append(row)
                p2.progress((j + 1) / len(ctrls))
            p2.empty()
            allr = st.session_state.get("b2_rows", [])
            allr = [r for r in allr if r["utterance"] != which] + rows
            st.session_state["b2_rows"] = allr
            st.session_state.pop("b2_err", None)
        except Exception:
            st.session_state["b2_err"] = traceback.format_exc()

    if st.session_state.get("b2_err"):
        st.error("Run failed:"); st.code(st.session_state["b2_err"])

    rows = st.session_state.get("b2_rows")
    if rows:
        df = pd.DataFrame(rows)
        st.subheader("Results (all utterances run so far)")
        if "budget_req_s" in df.columns and "solve_s" in df.columns:
            _bad = df[(df.solve_s < df.budget_req_s * 0.8)]
            if not _bad.empty:
                st.warning("Some rows have solve_s well below the requested "
                           "budget - either the solver proved optimality early, "
                           "or these rows are from an earlier run. Check run_ts.")
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download benefit_study_v2.csv",
                           df.to_csv(index=False).encode("utf-8"),
                           file_name="benefit_study_v2.csv", mime="text/csv",
                           key="b2_dl")

        st.subheader("Attribution test")
        st.caption("A cost difference counts only if the controller's objective "
                   "is below the BEST BOUND of alpha=0, i.e. below anything "
                   "alpha=0 could have achieved. Otherwise it is inside the "
                   "solver gap and proves nothing.")
        for u in df.utterance.unique():
            sub = df[(df.utterance == u) & df.feasible]
            base = sub[sub.alpha == 0.0]
            if base.empty or base.iloc[0]["best_bound"] is None:
                st.write("**" + u + "**: no feasible alpha=0 baseline.")
                continue
            lb0 = float(base.iloc[0]["best_bound"])
            spent = sub.viol_in_mean_min.fillna(0).max() > 0
            lines = []
            for _, r in sub.iterrows():
                if float(r["alpha"]) == 0.0 or r["obj_in"] is None:
                    continue
                ok = float(r["obj_in"]) < lb0
                lines.append(("PASS" if ok else "not attributable") +
                             " - " + str(r["controller"]) +
                             ": obj=" + format(float(r["obj_in"]) / 1e9, ".3f") +
                             "e9 vs alpha=0 bound " + format(lb0 / 1e9, ".3f") + "e9")
            st.write("**" + u + "** - allowance spent: " + ("YES" if spent else "NO"))
            for ln in lines:
                st.write("- " + ln)


ROUTES = {
    "1. Overview":              tab_overview,
    "2. Single Command":        tab_single,
    "3. Linguistic Benchmark":  tab_benchmark,
    "4. Optimization Study":    tab_baselines,
    "5. Real Milan Data":       tab_realdata,
    "6. Sensitivity Analysis":  tab_sensitivity,
    "7. alpha(z) Mapping":      tab_novelty,
    "8. Reviewer Study":        tab_reviewer,
    "9. Converged Sweep":       tab_converged_sweep,
    "10. Benefit Study":        tab_benefit_study,
}
ROUTES[tab]()
