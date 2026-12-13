# Experiments of the second revision (Applied Energy, APEN-D-26-23837)

Each script reproduces one experiment of the revised paper and writes a JSON run
record to `results/`. Every record contains the code revision, the solver and
Python versions, the seeds, scenario counts, time limits and context settings,
and for every solve its status, incumbent, best bound and gap, the enforced lower
bound, the first-stage schedule and the per-scenario outcomes on the independent
evaluation set.

| Paper | Script | Question | Output |
|---|---|---|---|
| E1, Table 9, Fig. 5 | `e1_point_vs_stochastic.py` | Point forecast vs scenario-based schedules | `e1_main.json`, `e1_main_traj.npz` |
| E2, Table 10 | `e2_budgets.py` | When does the violation budget bind; penalty-only controller | `e2_<panel>.json` |
| E3, Table 12, Fig. 6 | `e3_multiday.py` | Five representative days | `e3_D0.json` ... `e3_D4.json` |
| E4, Table 11 | `e4_policy_comparison.py` | alpha(z) vs two- and three-level rules (no solver) | `e4_policy_comparison.json` |
| E5, Table 13 | `e5_replanning.py` | Re-planning every 4 h on 12 independent days | `e5_replanning.json` |
| E6, Table 16 | `e6_parser_safety.py` | Medical flag and comfort window, archived predictions | `e6_parser_safety.json` |
| all | `paper_statistics.py` | Bootstrap intervals and McNemar / sign tests | `paper_statistics.json` |
| Fig. 5, 6 | `figures/fig_timeseries.py`, `figures/fig_days.py` | Figures | `figures/*.pdf` |

Common settings (`common.py`): comfort window 19-23, training seed 42 (scenarios
used for planning), independent seed 7 (64 evaluation scenarios), CP-SAT with
four search workers. Every evaluation fixes the first-stage HVAC and battery
modes of a schedule and solves only the recourse ("fixed-plan replay"), so the
out-of-sample comfort and euro figures do not depend on the planning gaps.

Run everything in order (about 2.5 h on two cores):

    bash experiments/run_queue.sh        # reads experiments/queue.txt

or one script at a time, e.g. `python -m experiments.e1_point_vs_stochastic 180 main`.

Because CP-SAT is stopped at a time limit and uses several threads, a rerun on
other hardware can return different incumbents within the reported gaps. The
out-of-sample evaluation of a stored schedule is exactly reproducible.

See `RUN_LOG.md` for how the stored records were produced, and
`MANIFEST.sha256` for checksums of the source files and records.
