# Run log of the stored records

* Code: the `src/` files of this revision (end-of-day battery condition,
  switching from `y_init`, lower bound rounded up, energy-cost output, medical
  fail-safe; `app.py`: window read-back). Each record's `provenance.commit` is
  the local commit in which these files were made (`dd78364`), and
  `src_modified_since_commit` is `false` for every record. The checksums in
  `MANIFEST.sha256` identify the same files after upload to GitHub.
* Environment: Python 3.13, OR-Tools 9.15.6755, two CPU cores.
* Date: 11-12 December 2026. The solver runs were executed one after another
  by `run_queue.sh`; the log is `results/logs/queue.log`.
* Renumbering after the run: an optional certification experiment (900 s
  re-solves) was dropped because the 180 s runs already certified the objective
  reduction in Table 10b. The later experiments were therefore renumbered:
  `e4_multiday` -> `e3_multiday`, `e5_policy_comparison` ->
  `e4_policy_comparison`, `e6_replanning` -> `e5_replanning`,
  `e7_parser_safety` -> `e6_parser_safety`. The solver records of the
  renumbered experiments (`e3_D*.json`, `e5_replanning.json`) were renamed and
  their `experiment` label updated; their content is otherwise unchanged and
  each carries a `renamed_from` field. The two experiments without a solver
  (`e4_policy_comparison`, `e6_parser_safety`) were simply re-run under their
  new names. The logs in `results/logs/` keep the original command names.
* `queue.log` shows a first start of E1 at 23:00:32 without an end: that run
  was stopped because it had started before the `src/` changes were committed,
  and E1 was restarted at 23:07:24. The two experiments without a solver were
  run directly, outside the queue.
