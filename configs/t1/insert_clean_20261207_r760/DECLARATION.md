# insert_clean_20261207_r760: clean case insertion (train on 70%, insert 30% without retraining)

Status: **exploratory, our choice, not a PI decision.** Every choice below is ours. Declared 2026-12-07 before any
unit of this study was run.

Code: `tools/t1_insert_clean.py` (driver and summary), `model/t1/insert_clean.py` (split, resumable training,
insertion, removal, adapter inputs); tests `tests/test_t1_insert_clean.py`. Shared core files
(`model/nnknn_model.py`, `model/common/core.py`) are used, not edited; nothing touches Table 1 or `tools/t1_run.py`.

    python tools/t1_insert_clean.py --study insert_clean_20261207_r760 --tasks <task> --seeds <seed>   # one job
    python tools/t1_insert_clean.py --study insert_clean_20261207_r760 --mode summarize               # after all jobs

## Question

The recorded insertion analysis (`tools/t1_paper_extras.py insert`, study paper_extras_20261206) inserted the
validation rows into recorded models; those rows had steered early stopping, so it was not clean. Here a model is
trained without the inserted rows and never sees them before they become cases: **how much of the gap between the
all-case model trained on 70% of the training rows and the one trained on all of them does inserting the other 30% as
cases, without retraining, recover?** Per insertion rule, per task type, pooled and per task, retrieval only and with
the pair random-forest adapter.

## What is run (one job = one task x seed)

| item | definition |
|---|---|
| tasks | the 29 tasks of `configs/t1/allcase_fix_20261206/` (14 classification, 15 regression; the `__acft` files are not used). Names: the config stem or the bare dataset name; an unknown or ambiguous name stops the run before anything starts. |
| seeds | evaluation seeds 50, 51, 52. |
| data | `model.t1.data.make_splits` with the dataset entry and split options of the task's config (transfer tasks: max_train 3000), i.e. the same train / validation / test rows and the same preprocessing as study allcase_fix_20261206_r760 (the split digest is checked against the recorded full-data unit). |
| 70/30 split | the TRAINING rows only: `sklearn.model_selection.train_test_split(arange(n_train), train_size=0.7, random_state=seed + 20261207, stratify=y_train)` for classification when every class has >= 2 rows and both sides can hold every class, otherwise unstratified (recorded as `stratified`); regression unstratified. Both index lists sorted (training-row order kept). Validation and test rows unchanged. |
| model | the task's all-case winner, family `nnknn_ac` of `model/t1/allcase_fix.py` (leaky glocal weights, softmax over every eligible case, `pre_topk_mask` false, floored class-mass NLL / MSE, identity leave-one-out), the single fixed candidate of the task's config (`grids.nnknn_ac`), `nnknn_core_settings` (batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10), refit epochs / patience 300 / 40, torch 1 thread. The grid's `fit_candidate` order: `torch.manual_seed(seed)`, `numpy.random.seed(seed)`, `allcase_fix.build` (knn_mean bias warm start on the 70% cases), then training. |
| training | `insert_clean.train` = `allcase_fix.train` (same operations in the same order; bit-identical without a run, tested) on the 70% rows, with the usual validation rows and early stopping (best state restored), plus resume checkpoints every 120 s (and at the stop) holding model, optimizer, best state, patience counter, history and RNG. |
| (a) core70 | the trained 70% core, test split scored once. |
| (b) ins_mean | the core plus every 30% row appended as a new case (its features and true label), nothing retrained; new bias and glocal mixing row = mean over the stored cases of the same class (classification; all cases when the class has none, counted in `ins_mean_fallback_cases`) or over all stored cases (regression). |
| (c) ins_nearest | the same, new bias and glocal row = mean over the stored cases tied at the minimum learned distance to the new row (`AllCaseFix.retrieve` distances, no exclusion; tied = within 1e-12 of the minimum; a copy of the nearest case when it is unique, order-independent otherwise). Diagnostics per unit: `ins_nearest_tied_row_share`, `_zero_dist_row_share`, `_max_ties`, `_mean_ties`, `_dist_median`, classification `_same_label_share`. |
| check of (b), (c) | the scores of the stored cases in the enlarged model must equal the core's on the first 256 test rows (max abs diff <= 1e-6, recorded as `ins_<rule>_identity_diff`), else the job fails. |
| (d) remove | the core with m = min(floor(n_core / 3), n_core // 3) random cases removed (`compact_cases` on a copy: softmax over the kept cases), `numpy.random.default_rng([seed, 20261208, repeat])`, 5 repeats, mean (per-repeat values kept). The same-scale control: the 30% insertion adds 3/7 ~ 0.43 n_core cases, the removal takes ~0.33 n_core away; both counts are recorded per unit (`n_inserted`, `n_removed` and the ratios). |
| (e) full | the recorded full-data core: unit `runs/t1/allcase_fix_20261206_r760/<task>/nnknn_ac/evaluation/<candidate>/s<seed>` (the same candidate id, seed and split digest; checked), read only. Retrieval-only (e) = its recorded `test_metrics` (classification wrong count = round((1 - accuracy) n_test), checked to be an integer). Never retrained here. |
| adapter | the pair random-forest adapter is the default reuse stage: Heuzi's `local_pair_random_forest` (RandomForest 64 trees, depth 12, max_features 0.7, leaf 5 or 20; `tools/t1_pair_random_forest.CANDIDATES`), retrieved-only training pairs (`retrieved_pairs`), K = 10 heaviest cases per query, modes `res` / `ren` (`model/t1/allcase_pair_adapter.py`). For arm `c70`: the context is built on the 70% core (`build_context` through `insert_clean.Retriever`; training queries = the 70% rows with leave-one-out), forests fitted on it, leaf x mode chosen on validation only (`adapter.selection_key`), the selection recorded before any test prediction; then the SAME forest and mode are applied to (a), (b), (c) and each removal repeat of (d) through `insert_clean.extend_context` (the case base of that variant; the core's feature mean / std and class prior; K = min(10, n - 1)). For arm `full`: the same procedure on the recorded full-data core (its training rows as training queries), test scored once: that is (e) with the adapter. The adapter's selection and fitting never see a test row. |
| adapter checks | the retrieval error of every recomputed adapter context must reproduce the retrieval-only error of the same case base (ins unit; for `full` the recorded trial metric) within 1e-6 (relative for regression), else the job fails. |
| context unavailable | when `build_context` refuses (e.g. a class absent from the core's cases, or a query without positive weight in its top K), the context unit records `available: false` with the reason and the adapter rows of that (task, seed, arm) are missing in the summary (listed). |

## Units and resumability

Run root `$NNKNN_RUNS` (`--root`), study `insert_clean_20261207_r760`, experiment `insclean_v1`:
`runs/t1/insert_clean_20261207_r760/insclean_v1/<task stem>/<unit>/s<seed>` with units `core70` (states `model`
= `{model_state, info}` rebuildable by `allcase_fix.from_state`, `split` = core / insert indices; records `row`,
`history`; per-epoch train and validation loss as steps), `ins` (records `row`; state `test_predictions`),
`ctx_c70`, `c70_l0`, `c70_l1`, `c70_eval`, `ctx_full`, `full_l0`, `full_l1`, `full_eval` (adapter: context, candidate
forests with their own resume checkpoints, selection + test rows). Event paths stay below 240 characters (checked by
`records.check_unit_paths` before anything runs; the longest is about 185 characters under /mnt/largedata/NN-KNN/runs with an 18-character host name).

A complete unit is never recomputed (a rerun prints `[recorded]` and opens nothing; tested). An interrupted `core70`
resumes from its last checkpoint (tested to reach the same state as an uninterrupted run); the other units are
deterministic and restart in place (records are logged only at the end, so no "already logged" error). A missing
recorded full-data unit makes the job fail with a clear message after the `core70`, `ins` and `c70` units are complete;
a rerun once the unit is there finishes only what is missing.

## Summary (`--mode summarize`, reads runs/ only; writes `results/t1/insert_clean_20261207_r760/`)

| item | definition |
|---|---|
| error | classification error (wrong / n_test), regression RMSE in train-standardised units (as the grid). |
| rows | one per task x seed x pipeline (`retrieval`, `pair_rf`) x method (`core70`, `ins_mean`, `ins_nearest`, `remove`, `full`); `rows.csv`. |
| pooled | per pipeline x scope (all, classification, regression; legacy and transfer when the prereg task list loads): A vs B over tasks with all seeds, W/T/L on the 3-seed mean (classification ties exact on the summed integer wrong counts; the removal's wrong count is the repeat mean), regression ties |d| <= 1e-9; GMR over tasks of error_A / error_B (0.5 / n offset for classification); two-sided Wilcoxon signed rank over the per-task mean log ratios (`tools/t1_pair_gate.compare`); Holm (`tools/t1_paper_main_table.holm`) within the five primary comparisons of each pipeline x scope: ins_mean vs core70, ins_nearest vs core70, core70 vs full, ins_mean vs full, ins_nearest vs full. Reference, not corrected: remove vs core70, ins_mean vs ins_nearest. Scopes overlap and are not jointly corrected. |
| recovery | per task (seed means) R = (core70 - ins) / (core70 - full), defined only where the 70% core is worse than the full-data core (classification: summed wrong counts core70 > full; regression: mean difference > 1e-9); pooled per pipeline x scope x rule: number of tasks with a positive gap, median R, aggregate R = sum(core70 - ins) / sum(core70 - full) over those tasks, counts with R >= 1 and R < 0. `recovery_per_task.csv`, `recovery_pooled.csv`. |
| per task | 3-seed means of every method, sizes (n_core / n_ins / n_removed), R per rule; `per_task.csv` and `summary.md`. |

## Known limits

- The 30% rows are new to the model's training and early stopping, but not to the preprocessing: feature scaling and
  (regression) the target standardisation of `make_splits` are fitted on the full training split, so that the test
  errors are in the same units as the recorded full-data core. This is a mild leak of the 30% rows' feature
  distribution and target mean / spread (no per-row label reaches the 70% core).
- The hyper-parameters are the full-data grid winner (selected on development seeds 20-21 with all training rows);
  they are not re-selected for 70% of the rows, which can favour (e) over (a).
- A gap R is a ratio of small differences on tasks where the 70% core is close to the full-data core: per-task R is
  noisy and can be far outside [0, 1]; the aggregate R and the W/T/L of ins vs core70 and ins vs full carry the answer.
- The removal control removes about a third of the core while the insertion adds about 3/7 of it: same scale, not the
  same count (the counts are reported).
- The pair-RF adapter for (e) is fitted here on the recorded full-data core with the same recipe; it is not the
  adapter of study handoff_pairrf_r760 (which sits on other units). The adapter of arm c70 is fitted once on the core
  and applied unchanged to the enlarged case base: the inserted cases take part as anchors through their features and
  labels, but no pair with an inserted case was seen by the forest.
- The nearest rule inherits the clamp of the learned distance: with negative effective weights many distances are
  exactly 0 and the tied set can be large (diagnostics recorded).
- `split_core` falls back to an unstratified split for the whole task when any class has fewer than 2 training rows
  (recorded as `stratified: false`). A class can then be missing from the 70% core: the adapter context is recorded as
  unavailable (those pair_rf rows are listed as missing) and the mean rule falls back for that class.
- Not run on r760 data while writing: the tests use synthetic splits (both task types) through the real grid trial path
  for the recorded full-data core; the job time and memory estimates are extrapolations (below). A one-seed smoke on
  r760 for one small task and for regression__tabarena_363705 before the full list settles time, memory and parity.

## Job estimates (job list of 2026-12-07)

One job = one task x seed; est_seconds = max(120, 1.5 x (core70 + eval + rf)), rounded to 10 s:

- core70 = 0.49 x fit_full x 2. fit_full is the allcase_fix_20261206_r760 `nnknn_ac` total of its summary section 6
  (5.11 h over 87 units, mean 212 s, max 2470 s) spread over tasks in proportion to n_train^2 x a per-task feature cost
  factor (from the recorded `insert` seconds); 0.49 = 0.7^2, x2 for epoch-count variance.
- eval = 1.25 x the recorded per-job `insert` time of study paper_extras_20261206 on r760 (sum of its 4 lines, mean of
  the three seeds): one `insert` line runs about 4-5 test-sized retrieval passes, a job here about 23 (8 case bases in
  `ins`, 8 in `c70_eval`, two contexts with leave-one-out train, validation and test).
- rf = 1.1 x RATE x 3D x 2K x [2 floor(0.7 n) + 2 n]: four forests per job (arms c70 and full x leaf 5 / 20), each on
  2K pair rows per training query (K = 10, both pair directions) with 3D pair features (D = the model input dimension,
  read with the driver's own `load_data` on accel); 1.1 for the validation probes every 16 trees and the resume
  pickles. RATE = 5.5e-5 s per (pair row x pair feature) for one 64-tree forest (depth 12, max_features 0.7, one
  thread), above the accel (Xeon E5620) measurements: 3.4e-5 regressor and 3.9-4.4e-5 classifier on 20k-40k synthetic
  rows with 30-120 features, 3.8e-5 at 687 features (linear in D holds), and 5.2e-5 on 60k rows at D = 10 (review).
  r760 is probably faster per thread, so these are upper-side figures.
- The forests dominate on the wide tasks: classification 363704 (D 229, about 9600 s per job), 363702 (D 250, about
  8500 s), 363711 (D 345, about 6000 s), 363681 (D 120, about 8700 s), regression 363705 (D 81, about 9300 s).
- mem_gb = max(2, ceil(1.5 x (recorded `insert` peak RSS + 3 x the pair matrix 2K n 3D x 4 bytes)), the insert2
  figure): 6 GB on 363631, 5 GB on 363623 / 363681 / 363686 / 363693 / 363702 / 363705, 3-4 GB on 363704 /
  363711 / abalone / car / regression wine, 2 GB elsewhere.

Total 87 jobs, about 50 CPU-hours estimated; peak 6 GB per job.
