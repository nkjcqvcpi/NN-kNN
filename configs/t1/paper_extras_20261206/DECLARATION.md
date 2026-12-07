# paper_extras_20261206: insert, timing and Zebra diagnosis on recorded all-case units (declared by us, 2026-12-06)

Status: **exploratory, our choice, not a PI decision.** Nothing here is confirmatory and no model is trained: the tool
reads recorded units under `runs/` and re-scores the recorded weights. Code: `tools/t1_paper_extras.py`; tests
`tests/test_t1_paper_extras.py`. Output: `results/t1/paper_extras_20261206/<part>/` with `units/<task>__s<seed>.jsonl`
per job and the report files.

    python tools/t1_paper_extras.py insert --tasks <task> --seeds <seed>     # one job (recorded removal rule)
    python tools/t1_paper_extras.py insert2 --tasks <task> --seeds <seed>    # one job (fixed-fraction removal, 2026-12-07)
    python tools/t1_paper_extras.py timing --tasks <task> --seeds <seed>     # one job (quiet host)
    python tools/t1_paper_extras.py zebra  --tasks <task> --seeds <seed>     # one job
    python tools/t1_paper_extras.py report --part all                        # after the jobs

## Shared

| item | value (our choice unless marked otherwise) |
|---|---|
| units | study `handoff_allcaseF_r760`: arms `allcaseF` (primary) and `maskedF` (secondary), experiments `<arm>_20261126`, 29 tasks, seeds 50-52, models `core` (`_core__tuned` state `objects`) and `F` (`tuned__F` checkpoint `model_state`; diabets: the declared reuse arm, i.e. the core). Loaded by `t1_audit_probe.p1_units` (which uses the `t1_faithfulness` helpers), imported unchanged. |
| checks | as `t1_audit_probe`: rebuilt split equals the row unit's recorded `task.split_indices`; stored cases equal the rebuilt training rows; slots equal the training rows (ids 0..n-1, capacity n); `core.evaluate` reproduces the recorded test metric (accuracy 1e-6, standardized RMSE 1e-5). Otherwise the line is `skipped` (no numbers); an exception is an `error` line; an absent unit folder a `missing` line. |
| prediction | pre-adaptation retrieval exactly as recorded: `core.evaluate` (eval mode, `model.retrieve(..., exclude_identical=False)`, weights @ labels, class mass normalised). All-case units: dense softmax over every eligible case; masked units keep their `top_k` and pre-top-k mask. The model's own `retrieve` is used unchanged (no reimplementation). |
| task names | the bare unit folder (`iris`, `regression__wine`, `tabarena_363614`) or the config stem (`classification__iris`); a bare name used by both task types (`wine`) is the classification task, as the unit folders name it. A name matching none of the 29 p1 tasks stops the run before any job starts (the audit probe silently skipped such names). |
| job | one (part, task, seed) = one process step, one file `<part>/units/<task folder>__s<seed>.jsonl` written atomically at the end of the job, one line per (arm, model). A file is done when all its lines carry the current `tool_version` (2) with status ok or skipped AND it holds every (arm, model) pair the call asks for (`--arms` x {core, F}; timing: allcaseF x `--models`). A call with fewer arms or models never drops the other pairs' lines (they are merged back when they carry the current version); `--force` reruns the requested pairs only. The full run uses the defaults (insert/zebra: both arms, both models; timing: model F). Lines written by tool_version 1 (first-index nearest rule) are not done and are rerun. |
| memory | queries are batched so that the [B, n, D] float32 temporaries of `retrieve` fit `--mem-mb` (default 1024), as the probe. Measured on a synthetic 3000-case classification model (D = 50, 640 val and 640 test rows, 4 glocal sets): `insert` 16 s and 1.4 GB peak RSS for one unit (a job has 4 units); `timing` 12.5 s for the four fractions at 7 repeats. |
| threads | torch 1 thread; OMP/OPENBLAS/MKL 1 (set before torch loads). |

## insert: adding solved cases without retraining

| item | definition |
|---|---|
| (a) | the recorded case base (the training rows), test split scored once. |
| (b) | the case base plus every validation row inserted as a new case (its features and true label), nothing retrained. The new slots are appended (new stable ids n..n+k-1); every learned parameter (feature weights F, encoder, tau, top_k, the stored cases' biases and glocal rows) is unchanged. A new case needs a bias and a glocal mixing row that were never learned; two rules, both reported: `mean` = mean bias and mean glocal row of the stored cases of the same class (classification; when the class has no stored case, the mean over all cases, counted in `b_mean_mean_fallback_cases`), mean over all stored cases (regression); `nearest` = the mean bias and mean glocal row over the stored cases tied at the smallest learned distance to the new row (the `retrieve` distances, which use each stored case's own glocal row; tied = distance <= row minimum + 1e-12). With a unique nearest case this is a copy of that case; with ties it is order-independent (tool_version 1 took the lowest training-row index, which on collapsed units depended on the order of the split). Ties are frequent: the distance is sqrt(relu(sum W (x - c)^2)), and with negative effective weights W the clamp sets many distances to exactly 0 (seed-50 smoke: yacht allcaseF core and F, maskedF F and iris maskedF F have every validation row at distance 0, tied with up to 17, 27 and 13 stored cases). Per unit reported: `b_nearest_tied_row_share` (rows with more than one tied case), `b_nearest_zero_dist_row_share` (rows whose minimum distance is exactly 0), `b_nearest_mean_ties`, `b_nearest_max_ties`, `b_nearest_distinct_sources` (stored cases in the union of the tied sets), `b_nearest_distinct_source_sets`, `b_nearest_dist_median`, classification `b_nearest_same_label_share` (mean over rows of the tied set's share with the row's label); the report has a ties table. On a unit with tied_row_share near 1 the `nearest` rule is a mean over a large tied set, not a nearest-case copy: read b_nearest there with that table. Mean rule fallback count: `b_mean_fallback_cases`. |
| check of (b) | the enlarged model with its new cases masked out (`case_mask`) must reproduce the recorded model's test probabilities / predictions to 1e-5 (`b_<rule>_identity_diff`), else an error line. |
| (c) control | the recorded case base with m = min(n_val, n - 1) training cases removed (`case_mask`, the model's own masking before normalisation), chosen by `numpy.random.default_rng([seed, 20261206, repeat])`, 5 repeats (the generator does not depend on the task, so tasks with equal n and n_val drop the same slot indices; harmless and deterministic); reported per repeat and as the mean over repeats. It measures what the same number of cases is worth to this model. |
| (d) | none: a reference with retraining would need training and is not part of this tool. |
| sizes (added 2026-12-07) | every line also records `n_cases`, `n_inserted`, `n_removed`, `insert_ratio` = n_inserted / n_cases, `remove_ratio` = n_removed / n_cases and `val_not_smaller` (n_inserted >= n_cases); recorded `insert` lines already hold the three counts and the report derives the ratios from them. The inserted count is the validation size, NOT a fixed share: on the uncapped legacy tasks it is about a third of the case base (validation 20% vs training 60% of the rows), on the capped transfer tasks (max_train 3000) it is 0.70x (363681), 0.77x (363686), 1.18x (363705), 2.54x (363693) and 3.00x (363631) the case base. Any earlier wording "about a third" holds for the uncapped tasks only. |
| metrics | test error = wrong / n_test (classification) or standardized RMSE (regression); NLL = `core.evaluate` `loss_pre` (class-mass NLL with its 1e-8 floor), classification only; NLL appears only in the per-task table, the pooled statistics use the error only. `b_<rule>_changed_queries` = test queries whose argmax (classification) or prediction (regression, > 1e-9) changes. |
| per task | mean over the ok seeds. |
| pooled | per arm x model x task type x comparison (b_mean vs a, b_nearest vs a, c vs a), over tasks with all 3 seeds ok (`report --min-seeds` changes this): means of a and b, d = b - a; W/T/L over tasks (W = lower error) with ties exact on the wrong counts summed over seeds (classification; for c the mean wrong count over repeats) and |d| <= 1e-9 (regression); the same over units (task x seed); GMR = exp(mean log(err_b / err_a)) over tasks with both errors > 0 (dropped tasks counted); Wilcoxon signed rank, two-sided, `zero_method="wilcox"`, on the task means (NaN with fewer than 2 nonzero differences). The masked arm is a separate, secondary block. |
| caveat | the validation rows steered early stopping and checkpoint selection of the recorded models (and the F sync stage), so (b) is optimistic for the model's fit to those rows; their labels were never cases before this tool. A clean version (train on 70%, insert the other 30%) needs training and is not part of this tool. |

## insert2: fixed-fraction removal control and size flags (added 2026-12-07; exploratory, our choice, not a PI decision)

Defect of the recorded `insert` control (c): m = min(n_val, n - 1) removes as many cases as there are validation rows;
on the capped transfer tasks 363631, 363693 and 363705 (validation larger than the 3000-case base) it leaves ONE case,
so (c) there measures a one-case model, not "what the same number of cases is worth". The recorded `insert/` lines keep
their meaning (that rule, unchanged code path when `remove_fraction` is not given) and are never rewritten.

| item | definition |
|---|---|
| output | `insert2/units/<task>__s<seed>.jsonl` (new files; `part: insert2`), report `insert2/report.md`, `units.csv`, `sizes.csv`, `per_task.csv`, `pooled.csv`. |
| (a), (b) | exactly as `insert` (same functions; tested to give the same (b) numbers). |
| (c) | m = min(floor(f n), n // 3) random training cases removed, f = `--remove-fraction` (default 1/3), so at least two thirds of the case base stay on every task; same generator and 5 repeats as `insert`. Lines carry `removal_rule: fraction` and `remove_fraction`; a job is done only when its ok lines carry the requested fraction. A non-default fraction needs its own `--out`. |
| flags | a task whose validation set is not smaller than its case base (n_inserted >= n_cases in a unit; with the 3000 cap: 363631, 363693, 363705) is flagged `large_val`. |
| report (both parts) | a size table per task (counts and both ratios, `large_val`); pooled rows in two scopes: `val<cases` (main; flagged tasks left out) and `all` (flagged tasks included); Holm over the three comparisons (b_mean, b_nearest, c vs a) of each scope x arm x model x task type, next to the unadjusted Wilcoxon p. Per-task rows show the ratios and the flag. |
| caveat | unchanged: (b) inserts validation rows that steered early stopping. The clean experiment is study `insert_clean_20261207_r760` (`configs/t1/insert_clean_20261207_r760/DECLARATION.md`). |

## timing: efficiency of the all-case model

| item | definition |
|---|---|
| tasks | iris, yacht, digits, abalone, tabarena_363681, tabarena_363705, tabarena_363631 (fixed list; the default of `timing`); arm `allcaseF`, model `F` (`--models core F` adds the core, same architecture). Model F rows time F's retrieval only (`retrieve` + weights @ labels, the pre-adaptation prediction); F's own post-adaptation stage is not timed. |
| case base sizes | the unit's case base subsampled to 10/25/50/100% (ceil(f n), at least 2), `default_rng([seed, 20261207, round(100 f)])`, via the model's own `compact_cases` on a copy. |
| queries | test rows: min(32, n_test) single queries (the first rows of a seeded permutation, `default_rng([seed, 20261207])`; `n_single_queries`, e.g. 30 on iris) and one batch of 256 rows (the permutation repeated when the test split is smaller). |
| latency | the retrieval prediction (`retrieve` + weights @ labels, as `core.evaluate`) per call; 2 warm-up passes, then `--repeats` (default 7) passes; per pass the median over the single queries; reported: median over passes (`single_ms_median`) and the minimum; batch: median over passes of the 256-row call (`batch256_ms_median`, `batch256_per_query_us` = that / 256). A batch larger than the memory budget is computed in chunks (`batch_chunk`). Single thread. `loadavg_1m` (os.getloadavg) is recorded in every row; the runner should run on a quiet host. |
| memory | resident peak during one call above the resident size before it (Linux: VmHWM reset through `/proc/self/clear_refs`), for 1 query and the 256 batch; None where the reset is unavailable. Small calls that fit already-mapped heap show 0. `batch_tensor_mb_estimate` = 3 x 4 bytes x chunk x n x D (the three [B, n, D] temporaries). |
| explanation size | for every test row: the smallest number of cases whose sorted weights reach 50% / 90% of the retrieval mass; median and mean over test rows (90%: also the 90th percentile), at each case base size. |
| pair RF | where the recorded units of study `handoff_pairrf_r760` exist under the run root (`pairrf_v1/<dataset>/ctx_<arm>`, `<arm>_eval` and the selected candidate unit; arm F, diabets: core): the added cost per query of the adapter on the K = 10 anchors, given the retrieval output (not timed again): top-K selection, train-standardised query features, the selected forest's pair predictions and the selected `res`/`ren` combination (`allcase_pair_adapter.predict_modes`). Single query and a batch of up to 256 rows, same warm-up and repeats. Check: on the first rows of the test split the result must equal the recorded test predictions of the selected unit (`pairrf_test_pred_max_abs_diff`, reported, not a gate). Full case base only. Missing units give `pairrf_status: missing`; an exception while loading or timing the adapter gives `pairrf_status: error` with `pairrf_error`, and the four retrieval rows of the line are kept. A done timing job is not rerun when pair-RF units arrive later unless `--redo-pairrf` (reruns done jobs whose pair-RF row is not ok) or `--force` is given. Not verified on real units: no pair-RF unit was on the host where the tool was written. |
| case-based CDH | left out. Its selected bank is not stored: rebuilding it needs the source model, the frozen-first-tier check over the training split and Heuzi's 12 pair banks (`tools/t1_allcase_cbcdh.make_banks`), which is not cheap and was not available to verify here. |
| writes | nothing under `runs/` (units are only read). |

## zebra: why the all-case model collapses on Zebra

| item | definition |
|---|---|
| units | tasks zebra and zebra_special, seeds 50-52, arms allcaseF and maskedF, models core and F (classification only). |
| curves | core: the `history.core` record of `_core__tuned` (epoch, train loss, val loss, val metric = accuracy); F: the `history.sync` record of `tuned__F` (epoch, phase, L_pre, val_L_pre, val_L_post, val_err_pre, val_err_post). Written to `curves.csv`. |
| best epoch | core: recomputed with the rule of `core.train_retrieval` (first strict minimum of the validation loss, improvement > 1e-9, restarted after a checkpoint that changed the state) and compared with the recorded `TrainResult.best_epoch` of the `objects` state; F: the row's `sync_best_epoch` (selection on `val_L_post`). `early` = best epoch within the first 10% of the epochs run (at least epoch 1); `no_val_gain` = validation accuracy at the core best epoch not above epoch 1, defined only for a core best epoch above 1 (null at best epoch 1, where it would compare epoch 1 with itself); `core_run_val_gain` = maximum validation accuracy over the run minus epoch 1 (whether the run ever improved on epoch 1, independent of the selected epoch). The reading counts both, among failing and non-failing all-case units. |
| distributions | predicted class (argmax of the class mass) counts on the train stream (leave-one-out by stable id, as training), validation and test, against the true counts. `degenerate` = the most predicted class holds >= 95% of the stream. |
| parameters | tau, top_k, biases (mean, sd, min, median, max, mean per class; the recorded initial bias), effective feature weights W = leaky(G) @ leaky(F) (per-feature mean and negative share; overall negative share), and from `t1_audit_probe.probe_model`: share of test (and train) queries whose top-1 case is a collapsed non-duplicate pair (distance < 1e-8), unexposed-case share; F rows also the adapter temperature `tau_task` of the row. |
| failing | recorded test error > 0.10. The recorded test error is the pre-adaptation one: core 1 - test accuracy, F 1 - `test_accuracy_pre` (the metric the loader reproduces). F lines also carry `recorded_test_err_post` = 1 - `test_accuracy_post` of the row (report column `post`); `failing` uses the pre-adaptation error (zebra s50 allcaseF F: pre 0.455, post 0.500). The reading section lists, per failing unit, only the numbers above (predicted vs true test counts, degenerate streams, best epoch and flags, collapsed top-1 share) and counts the flags over failing and non-failing all-case units. |

## Known limits

- Everything uses the recorded seeds 50-52 splits, already used by p1; nothing here selects anything.
- (b) inserts validation rows that influenced model selection (caveat above); clean version: insert_clean_20261207_r760.
- `insert` (c) on 363631, 363693, 363705 removes all but one case (recorded rule); use `insert2` (c) instead.
- The `large_val` flag (n_inserted >= n_cases) keeps 363681 (0.70x) and 363686 (0.77x) in the main scope of the old
  `insert` report although their recorded (c) removed 70-77% of the case base: there too the old (c) is far from a
  same-scale control (the size table prints `remove_ratio`). `insert2` (c) removes at most n // 3 on every task.
- The tool exits 0 even when a job writes only `missing` / `error` lines (existing behaviour, kept). A supervisor
  counts such jobs as successes: check the line statuses or the report's completeness table after the run; a rerun
  redoes those jobs (a job is done only when its lines are ok).
- The per-job jsonl lines live under `results/` (this tool's design), not as TensorBoard units under `runs/`; `insert2`
  inherits this. It reads only `runs/`; its lines are derived evaluations of recorded units, not run records.
- insert2 job estimates (job list, 2026-12-07): est_seconds = max(60, 2 x the largest recorded per-job `insert` time
  (sum of the 4 line `seconds`, worst of the three seeds) + 30 s). The factor 2 covers the new (c), which on the
  flagged tasks now evaluates about 2000 cases instead of 1. mem_gb = max(2, ceil(1.75 x recorded peak RSS)), i.e.
  5-6 GB on 363631 / 363693 / 363705 / 363681 / 363702 / 363686 / 363623 (recorded peak 3383 MB on 363631).
- Timing numbers depend on the host; rows carry the load average, and comparisons should stay within one run.
- The pair-RF timing path is covered by a test on a built context with a stub forest only.
