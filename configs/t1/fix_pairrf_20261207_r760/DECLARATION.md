# fix_pairrf_20261207_r760: pair random-forest adapter on the audit-fixed all-case core (acft) vs the control (ac)

Status: **exploratory, our choice, not a PI decision.** Every choice below is ours. Declared 2026-12-07 before any
unit of this study was run.

Code: `tools/t1_fix_pairrf.py` (driver and summary), `model/t1/fix_pairrf.py` (per-query flags); tests
`tests/test_t1_fix_pairrf.py`. The adapter is fitted through `tools/t1_insert_clean.adapter_arm`, the function that
fitted it on the control in study insert_clean_20261207_r760 (arm `full`), called unchanged. Shared core files
(`model/nnknn_model.py`, `model/common/core.py`) are used, not edited; nothing touches Table 1 or `tools/t1_run.py`.
**No core is trained or retrained here**: both cores are recorded units of study allcase_fix_20261206_r760.

    python tools/t1_fix_pairrf.py --study fix_pairrf_20261207_r760 --tasks <task> --seeds <seed>   # one job
    python tools/t1_fix_pairrf.py --study fix_pairrf_20261207_r760 --mode summarize               # after all jobs

## Question

Study allcase_fix_20261206_r760 retrained the all-case retrieval core with the math audit's fixes. The control
`nnknn_ac` has 20% negative effective weight entries and a collapsed top-1 case (learned distance < 1e-8 without an
input duplicate) for 10.5% of test queries; `nnknn_acft` (every fix, tau re-selected) has none of either, and its
retrieval error against the control is 10/3/16, GMR 1.024, n.s. The paper's reuse stage is the pair random-forest
adapter. **Does the adapter's gain, and the model's standing, depend on the negative weights / collapsed neighbours of
the unfixed core?** Three readings: (1) acft + pair RF vs ac + pair RF; (2) each core's pair RF vs its own retrieval
only (and whether the gain differs between the cores); (3) for regression, the share of applied corrections that point
the wrong way on test, for both cores; plus a split of the adapter's effect by query (queries that the ac core collapses
or sends to a case with negative weights vs the others).

## What is run (one job = one task x seed)

| item | definition |
|---|---|
| tasks | the 29 tasks of `configs/t1/allcase_fix_20261206/` (14 classification, 15 regression). Names: the config stem or the bare dataset name; an unknown or ambiguous name stops the run before anything starts (`tools/t1_insert_clean.resolve_task`). |
| seeds | evaluation seeds 50, 51, 52. |
| data | `model.t1.data.make_splits` with the dataset entry and split options of the task's config (`tools/t1_insert_clean.load_data`): the same train / validation / test rows as allcase_fix_20261206_r760. The `__acft.yaml` file of the task is checked to hold the same dataset entry and splits, and its four candidates to equal the ac winner's parameters except tau. The split digest is checked against both recorded units. |
| acft core | the recorded unit `runs/t1/allcase_fix_20261206_r760/<task>/nnknn_acft/evaluation/<cid>/s<seed>`, where `<cid>` is the one candidate of the task's acft tau grid {0.25, 0.5, 1.0, 2.0} that has a complete evaluation unit for this seed (none: the job fails with "never trained here"; several: it fails as ambiguous). Read only; rebuilt with `allcase_fix.from_state` and checked to reproduce the recorded test metric (classification exactly, regression within 1e-5 relative). |
| adapter (arm `acft`) | `tools/t1_insert_clean.adapter_arm(..., arm="acft")`, i.e. the same functions, settings and order as arm `full` of insert_clean_20261207_r760: `adapter.build_context(insert_clean.Retriever(model), data, K=10)` (training queries = all training rows with leave-one-out by case id), `retrieved_pairs`, Heuzi's `local_pair_random_forest` candidates `l0` / `l1` (RandomForest 64 trees, depth 12, max_features 0.7, min_samples_leaf 5 / 20; `tools/t1_pair_random_forest.CANDIDATES`), `fit_forest(seed=seed)`, leaf x mode (`res` / `ren`) chosen on validation only (`adapter.selection_key`, recorded before any test prediction), test scored once. The context's retrieval error must reproduce the recorded test metric within 1e-6 (relative for regression), else the job fails. A context that cannot be built is recorded as unavailable (listed as missing). |
| ac side | NOT refitted: the recorded units `ctx_full` and `full_eval` of study insert_clean_20261207_r760 (the pair RF fitted on the recorded `nnknn_ac` unit with the identical recipe above). **Both sides use the identical recipe and code path** (same function, K, candidates, selection rule, seeds, splits); only the core differs. |
| query flags | units `qd_ac` and `qd_acft`: `model/t1/fix_pairrf.query_flags` on the test rows with the recorded core (ac read from its allcase_fix evaluation unit, also checked to reproduce its recorded metric): per query, top-1 case collapsed (learned distance < 1e-8 and not an exact input duplicate, as `allcase_fix.diagnostics`), top-1 case is an exact duplicate, top-1 case has a negative effective weight entry, attention mass on collapsed cases and on cases with a negative weight entry, top-1 weight. The total of collapsed top-1 queries is compared with the recorded `allcase_fix_diagnostics.test_top1_collapsed` (recorded as `matches_recorded_collapsed`; a mismatch is reported in the summary, not fatal). The recorded weight-sign diagnostics are copied into the unit row. |

## Units and resumability

Run root `$NNKNN_RUNS` (`--root`; the source studies through `--source-runs` / `--ins-runs`, default the same root),
study `fix_pairrf_20261207_r760`, experiment folder `insclean_v1` (the folder of the reused insert_clean code path):
`runs/t1/fix_pairrf_20261207_r760/insclean_v1/<task>/<unit>/s<seed>` with units `ctx_acft` (state `context`),
`acft_l0`, `acft_l1` (forests with their own resume checkpoints), `acft_eval` (selection, test rows, test
predictions), `qd_acft`, `qd_ac` (state `flags`, record `row`). The configs of the adapter units carry insert_clean's
protocol record (they are made by its functions); the arm name `acft` and the source identity (`acft` = the recorded
acft unit) tell them apart. Event paths stay below 240 characters (checked before anything runs; the longest is about
185 characters under /mnt/largedata/NN-KNN/runs).

A complete unit is never recomputed (a rerun prints `[recorded]` and opens nothing; tested). An interrupted forest
resumes from its checkpoint; the other units are deterministic and restart in place.

## Summary (`--mode summarize`, reads runs/ only; writes `results/t1/fix_pairrf_20261207_r760/`)

| item | definition |
|---|---|
| error | classification error (wrong / n_test), regression RMSE in train-standardised units (as the grid). `_ret` = retrieval only (the adapter context's all-case prediction `p0_all`, equal to the recorded unit's metric), `_rf` = with the pair RF. The stored predictions are checked to reproduce each unit's recorded errors. |
| rows | one per task x seed x core (`rows.csv`): errors, wrong counts, selected leaf / mode, fixed / harmed counts, regression wrong-direction counts, the core's tau, negative-weight and collapse diagnostics. |
| scopes | all, classification, regression, legacy, transfer (prereg task lists through `tools/t1_paper_main_table.load_tasks`), no_zebra (all without classification__zebra and classification__zebra_special). Scopes overlap and are not jointly corrected. The prereg groups must load and cover all 29 tasks (20 legacy + 9 transfer), else the summary stops (no silent fallback). |
| primary (Holm within scope, 4 tests) | acft_rf vs ac_rf; ac_rf vs ac_ret; acft_rf vs acft_ret (all through `tools/t1_pair_gate.compare`: W/T/L on the 3-seed mean, classification ties exact on the summed integer wrong counts, regression ties |d| <= 1e-9; GMR with the 0.5/n classification offset; two-sided Wilcoxon over the per-task mean log ratios; for a plain A vs B the absolute and log-ratio signs agree per seed). gain(acft) vs gain(ac): **every statistic on the relative (log-ratio) scale**: per task D = seed mean of log((rf + eps) / (ret + eps)) of acft minus that of ac (eps = 0.5/n classification, 0 regression); W/T/L = sign of D (win = D < 0: the adapter cuts acft's error by a larger factor than ac's); classification ties and signs exact on the integer wrong counts (D = 0 iff prod_s (2 w_acft_rf + 1)(2 w_ac_ret + 1) = prod_s (2 w_acft_ret + 1)(2 w_ac_rf + 1), same n per seed on both cores, checked), regression ties |D| <= 1e-9; a tied task enters the Wilcoxon test with D = 0; GMR = exp(mean D); two-sided Wilcoxon over D. A regression task with a zero error (log undefined) is counted as `undefined` and left out of all three. The absolute change difference (mean of (acft_rf - acft_ret) - (ac_rf - ac_ret)) is kept per task in `summary.json` as a descriptive number only; `scale_disagreements` counts the tasks where its sign is opposite to D's (the two scales can disagree, e.g. n = 100, acft 3 -> 2 wrong, ac 20 -> 18: absolute +1, D = -0.23; this is why one scale is used). Holm: `tools/t1_paper_main_table.holm`. `tasks` counts only tasks with every seed of all compared methods: a task with any missing unit drops out of that comparison (read the count against 29 in scope `all`; the missing list is in `summary.md`). |
| reference (not corrected) | acft_ret vs ac_ret (reproduces the allcase_fix comparison on the same units), acft_rf vs ac_ret. |
| wrong direction (regression) | as in the pair-RF summary (`tools/t1_allcase_pair_rf.py`): `tools/t1_adaptation_diagnostics.regression_diagnostics(p0_all, final, target)`; an applied correction is one with |final - p0_all| > its EPS; wrong direction = applied with the opposite sign of the residual target - p0_all; rate per unit = wrong / applied; reported per scope and core as the mean over units, the pooled ratio and the mean worsened rate (`wrong_direction.csv`). Classification analogue: fixed / harmed counts and harmed / (fixed + harmed) (`classification_changes.csv`). |
| query groups | from the ac core's flags (`ac_top1_collapsed`, `ac_top1_neg_case`, True / False), both cores on the same test queries, pooled over tasks and seeds per task type: classification retrieval / RF error, fixed, harmed; regression RMS over the queries before / after, applied corrections, wrong direction (`query_groups.csv`). Descriptive, no test. |
| source checks | the summary stops (AssertionError) when (a) an eval unit was not made from the recorded context unit it sits next to; (b) the ac and acft context test targets of a (task, seed) differ elementwise (other split or row order); (c) a core's adapter context and its query-flag unit read different recorded core units (ctx `source` identity vs qd `source` identity: catches a redone insert_clean `full` arm or a redone allcase_fix unit); (d) the stored predictions do not reproduce a unit's recorded errors. With no recorded adapter unit for either core (e.g. a wrong run root, or insert_clean_20261207_r760 absent) it still writes the files with the missing list, prints an error and exits with status 2. |
| per task | 3-seed means of the four methods, the cores' negative-entry share, top-1 collapsed share, wrong-direction rate, selected modes and acft tau (`per_task.csv`, `summary.md`). |

## Known limits

- The adapter's training contexts use `insert_clean.Retriever`, which leaves a training query out by case id only (`distance_exclusion=False`), as arm `full` did on ac. acft itself was trained with the id-or-distance leave-one-out, so for acft the adapter does NOT use the distance leave-one-out of its training: a training query still sees exact duplicate training rows at distance 0. Both sides use the same rule (like-for-like, identical recipe), but on tasks with duplicate rows (the zebra tasks) the acft adapter's training pairs include such zero-distance neighbours.
- The acft adapter units are made by insert_clean's functions unchanged, so their configs carry insert_clean's PROTOCOL record (its DECLARATION path) and sit under the `insclean_v1/` folder of this study. The study folder, the arm name `acft` and the source identity (the recorded acft unit) identify them; this declaration is the one that applies. The query-flag units carry this study's protocol.
- The two cores differ in more than the weights: acft also has the log-space class loss, the distance leave-one-out
  and the re-selected tau. The comparison answers "fixed core vs unfixed core", not "negative weights alone"; the query
  split by the ac flags is the closest look at the collapse itself and is descriptive.
- The ac adapter units were fitted in another study (insert_clean_20261207_r760) by the same function; that study's
  arm `full` must be complete (it was: its summary lists 0 missing on 2026-12-07). If they are redone after the qd
  units of this study, the source checks above stop the summary; a redo that reads the same recorded core unit and
  the same split passes (it is then the same recipe on the same inputs).
- Query groups pool tasks of very different sizes (the large transfer tasks dominate); per-task numbers are in
  `per_task.csv`.
- The zebra tasks (the collapse case of the paper extras) are tiny; the no_zebra scope shows that they do not carry the
  pooled result.
- Not run on r760 data while writing: the tests use synthetic splits (both task types) through the real grid trial
  path for both recorded cores and the real insert_clean arm `full`; time and memory figures are extrapolations
  (below). A one-seed smoke on one small task and on classification__tabarena_363704 settles them.

## Job estimates (job list of 2026-12-07)

One job = one task x seed; est_seconds = max(120, round(1.5 x (rf + 0.5 x eval_ic + 30), -1)):

- rf = 1.1 x RATE x 3D x 2K x 2n: two forests (leaf 5 / 20) on 2K pair rows per training query (K = 10, both pair
  directions), n training queries, 3D pair features; RATE = 5.5e-5 s per (pair row x pair feature) for a 64-tree
  forest (accel measurements, see configs/t1/insert_clean_20261207_r760/DECLARATION.md 'Job estimates'); n and D are
  the insert_clean sizing (read with the driver's own `load_data` on accel).
- 0.5 x eval_ic: eval_ic is insert_clean's retrieval-pass estimate (1.25 x the recorded r760 `insert` line seconds,
  about 23 test-sized passes); a job here runs the acft context (train leave-one-out, validation, test) and about 5
  test passes (two reproduction checks, two flag passes, the forest's test application). 30 s for start-up and loads.
- mem_gb = the insert_clean figure of the task (1.5 x (recorded peak RSS + 3 x the full-n pair matrix)): 2-6 GB.

Total 87 jobs, about 26 CPU-hours estimated (the wide classification transfer tasks dominate: 363704 about 5600 s per
job, 363702 / 363681 about 4400 s, regression 363705 about 3800 s); peak 6 GB per job (regression 363631). The job list (`/srv/joker/tmp/nnknn-wave2b/fixrf/jobs.jsonl`, generator
`gen_jobs.py` next to it) is scratch: its sizing input is insert_clean's estimate detail on accel scratch, not in the
repository. The summary is not a job: run it after the 87 jobs (a few minutes, about 1-2 GB; it loads the contexts one
after another).
