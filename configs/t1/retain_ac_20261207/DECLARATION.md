# RETAIN on all-case cores (study `retain_ac_20261207_r760`), and why REVISE is not rerun

Status: **exploratory, our choice, not a PI decision.** Written 2026-12-06. No result of this study is known when this
is written. Nothing here replaces a PI decision.

Code: `tools/t1_retain_ac.py` (self-contained driver; `run`, `report`, `revise-check`, `jobs`), tests
`tests/test_t1_retain_ac.py`. Run root `runs/t1/retain_ac_20261207_r760/`; summary `results/t1/retain_ac_20261207_r760/`.

## 1. Finding: how the recorded REVISE and RETAIN studies train and score

### REVISE (`revnoise_20261130_r760`, tables in `results/t1/revnoise_20261204_full/`)

- Entry point `tools/t1_revise_noise.py` (`NoiseRunner`, a subclass of `tools/t1_run.Runner`), configs
  `configs/t1/revnoise_20261130/classification__<task>__n10|n20.yaml` (28 = 14 classification tasks x 2 rates, built by
  `mkcfg.py` there), summary `tools/t1_revnoise_summary.py`. Regression is not covered (no relabel).
- Core: the p1 all-case F core config (`configs/t1/handoff_20261126/p1-allcase/allcaseF/`), i.e. **`pre_topk_mask:
  false`** with the review_gridallcase winners, 300/40 epochs, batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10,
  knn_mean bias warm start, **retrained on the noisy labels** per (task, rate, seed). Seeds 50, 51, 52.
- Noise: uniform relabel to another class of `floor(rate n_train + 0.5)` training rows, rates 0.10 and 0.20, seeded by
  (seed, rate, salt 20261130); validation and test stay clean.
- Signals (flaggers; lowest key flagged first, ties by case id): `provenance_only` (Q = (C+1)/(C+H+2) when evidenced,
  else 0.5), `bias_only` (within-cohort percentile of the current learned bias, B), `random`, `oracle`,
  `self_confidence` (train-LOO probability of the given label), `knn_shapley` (learned scores, K = core top_k),
  `knn_shapley_raw` (Euclidean input distance, K = 5), `loo_value`, `knn_shapley_raw_valref`; detection only:
  `knn_shapley_valref`, `loo_value_valref`. Statistics: train_loo, per_checkpoint, no counterfactual.
- Scoring: detection AUROC / AP / precision at the noise count on the trained core before any edit; repair at budgets
  f = 0.05 and 0.10 of n_train (drop M1drop; simulated reviewer M1, M2 = + 5 epochs at lr x 0.1, matched control MC).
- **It is already on all-case cores, the same core as `nnknn_ac`:** `tools/t1_retain_ac.py revise-check` finds all 28
  configs equal to the nnknn_ac CoreConfig of `configs/t1/allcase_fix_20261206` (pre_topk_mask false, same winner, same
  epochs/patience/batch/learning rates; the keys neither sets are CoreConfig defaults in both). The audit probe
  (`results/t1/audit_probe_20261205/report.md`, M4) measured 0.00% unexposed cases on the 84 revnoise cores (the 33-61%
  is the masked handoff cores), and `allcase_fix_20261206_r760` section 7 shows nnknn_ac equal to the tools/t1_run
  all-case core on all 14 classification tasks (0/14/0, d = 0). There is no masked REVISE study, so a masked vs
  all-case REVISE comparison would need a new masked run, not an all-case one.
- Consequence: **`revnoise_ac_20261207_r760` is not run** (it would retrain the same cores with the same seeds,
  splits, noise draws and flaggers; a bit-level rerun of `revnoise_20261130_r760`). The all-case REVISE tables are the
  recorded ones. See `configs/t1/revnoise_ac_20261207/DECLARATION.md`.

### RETAIN (masked; tables in `results/t1/retain_20261204_full/`)

- Entry point `tools/t1_run.py` `type: retention` (`Runner.run_retention`) in the studies `plan_full_r760`
  (`retention__<tt>`: 20 legacy tasks + synthetic_diag, K curve 0.05-0.9 for our policies on part of them),
  `handoff_newpol_r760` (`newpol_retention__<tt>`), `handoff_kcurve_r760`, `retain_transfer_r760` (the 9 TabArena
  transfer tasks, `configs/t1/retain_20261130/transfer_*.yaml`) and `retain_ecpaper_r760` (optional energy_compress at
  margin 0.1). Summary `tools/t1_retain_table.py` (`dump` from runs/, `table`).
- Core: the tuned **masked** core (`core_by_dataset` of `configs/t1/confirm_final_20261013`, **`pre_topk_mask: true`**,
  top_k 3/5/10), 300/40 epochs, knn_mean. Seeds 30, 31, 32. K = 0.2, 0.5, 0.75 of the training cases, exact capacity.
- Signals (policies; higher keep priority kept first, cohort floor min_per_cohort 2, ties by case id): ours
  `bias_current` (raw learned bias), `bias_normalized` (within-cohort percentile B), `provenance_only` (Q when
  evidenced, else 0.5); references `random`, `stratified`, `kcenter` (greedy farthest point in learned distance),
  `coverage_reachability`; external `rc_cnn`, `crr`, `bbnr`, `enn`, `energy_compress` (hinge margin 0.2;
  regression squared error), `knn_shapley` (K = core top_k), `loo_value` (`model/t1/baselines.py`; fill_policy
  random; regression solve_tolerance 0.5); optional `energy_compress_paper` (margin 0.1). `self_confidence` is a
  REVISE flagger only; `energy_compress` and `kcenter` are RETAIN policies only.
- Statistics: train_loo (every training case a query, own id excluded), per_checkpoint, no counterfactual,
  smoothing 1, evidenced = retrieval count >= 2 and activation mass >= 0.1 (a case counts as retrieved by a query when
  its weight > 1e-6), within-cohort percentile, bias_source current, regression success tolerance 0.5.
- Scoring: test accuracy / RMSE after a 30-epoch finetune at lr x 0.1 continuing the core's Adam state (best
  validation state kept, the start included) and without it (`test_nofinetune_*`); full-memory core `fullmem_*`.
- All-case switch: the core's `pre_topk_mask` key exists (tools/t1_run reads it from `core`/`core_by_dataset`), but
  no all-case RETAIN config or study exists, and tools/t1_run.py may not be used for new training (working-tree edits
  by another author). Hence a self-contained driver.

## 2. What is run (study `retain_ac_20261207_r760`)

| item | value (our choice unless quoted) |
|---|---|
| tasks | the 29 tasks of `configs/t1/allcase_fix_20261206` (14 classification, 15 regression); dataset entries and splits from those files (transfer `max_train` 3000). Unknown task names raise. synthetic_diag (in the masked tables) is not one of the 29 and is left out of the comparison. |
| core | `nnknn_ac`, the control of allcase_fix_20261206: the task's all-case grid winner (pre_topk_mask false) through `nnknn_core_settings` (batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10), `build_model` + `train_retrieval`, 300 epochs, patience 40, knn_mean warm start; tested equal (state for state) to `tools/t1_grid_search.fit_candidate('nnknn', winner)`. Trained once per (task, seed) on seeds 30-32 (new cores: the recorded nnknn_ac units are seeds 50-52). |
| seeds | 30, 31, 32: the masked RETAIN seeds, so masked and all-case units pair on the same split (n_before checked). Not the evaluation seeds 50-52 of the project; the masked declaration explains why the RETAIN table uses 30-32. |
| K | 0.2, 0.5, 0.75 (K = max(1, round(k n_train)), exact capacity). The masked K curve (0.05, 0.1, 0.33, 0.9) is not rerun. |
| policies | all 14: random, stratified, bias_current, provenance_only, bias_normalized, kcenter, coverage_reachability, rc_cnn, crr, bbnr, enn, energy_compress, knn_shapley, loo_value. Not rerun: `energy_compress_paper` (optional arm), the efficiency block (`eff_*`, timing only) and `ch_reliability`. |
| settings | statistics, retention base (min_per_cohort 2, activation_threshold 0.05, zero_reachability zero, ...), external-method settings (fill_policy random; classification energy_margin 0.2; regression solve_tolerance 0.5) and the finetune (30 epochs, lr x 0.1) copied from `configs/t1/retain_20261130/transfer_*` (checked by the tests). |
| units | `retac__<task_type>/<dataset>/_core/s<seed>` (model + Adam state, history, full-memory and validation metrics, audit diagnostics) and `retac__<task_type>/<dataset>/<policy>_K<k>/s<seed>` (finals with the masked names, maintenance summary, finetune history, kept case ids, final weights). |
| resume | a complete unit is never redone; the core trains with train_retrieval's resume checkpoints; an interrupted policy unit restarts in place. Units consume no global RNG (random/stratified use default_rng(seed); the finetune batch order its own generator seeded with the core seed), so the order and subset of units run change no number (tested). |
| threads | 1 per job (`torch.set_num_threads(1)`, OMP_NUM_THREADS 1); one main job per (task, seed) (core + policies) and, where energy_compress is estimated above 20 min, one energy_compress job per K that waits for the core: 195 jobs (section 4). |

## 3. Report (`tools/t1_retain_ac.py report`, reads runs/ only)

Writes to `results/t1/retain_ac_20261207_r760/`: the dumps (`units_allcase.jsonl`; `units_masked.jsonl` via
`tools/t1_retain_table.py`'s dump of its recorded studies), `allcase_tables/` (the masked study's own tables, same
code, on the all-case units: completeness, same-K table, direct W/T/L of ours vs every reference, curve),
`masked_vs_allcase.csv`, `within_core_vs_refs.csv`, `allcase_cores.csv`, `report.md`:

- per policy and K: test error masked vs all-case (paired by task and seed, n_before equal), W/T/L, GMR (all-case /
  masked), Wilcoxon on per-task differences, Holm over the 42 cells of one (metric, task type) block; plus the
  full-memory cores themselves;
- inside each core: every policy vs `random` and vs `energy_compress` at the same K (pairs need the same core: equal
  fullmem metric and loss), W/T/L, GMR, Wilcoxon, Holm over the 39 cells of a block;
- all-case core diagnostics: unexposed share (total training-stream weight < 1e-6), evidenced share, bias drift
  (learned - warm start), epochs, fit hours.
Definitions: error = 1 - accuracy or RMSE (standardised target); a task enters a cell with all 3 seeds; ties:
classification equal summed integer wrong counts (n_test from the all-case core of the same split), regression
|d| <= 1e-9; W = the second arm better; GMR < 1 = the second arm better. Both metrics: after finetune and without.

## 4. Cost and memory (estimate, not measured on r760)

- Training: per-epoch model from the allcase_fix declaration's accel measurement (3000 rows, 1 thread: raw
  2.62 + 0.224 D s, mlp 8.6 s; quadratic in n), confirmed by the accel smoke on tabarena_363681 (n 3000, D 120: about
  30 s per core epoch, 7.5 s per finetune epoch at K 0.2). Per (task, seed): 200 core epochs (nnknn_ac: mean 146,
  13 of 87 units at 300) + audit + 14 policies x (31 finetune epochs x K) + selection. Other selections measured on
  that smoke (K 0.2, n 3000): kcenter 18 s, coverage_reachability 26 s, rc_cnn 23 s, crr 17 s, bbnr 18 s, enn 20 s,
  knn_shapley 17 s, loo_value 19 s.
- **energy_compress is the dominant cost on all-case cores.** `baselines._energy_compress` recomputes, after every
  deletion, the removal deltas of every reference query that has the deleted case in its neighbourhood; on a masked
  core that is a few queries (top-k), on an all-case core it is every query against every case ([n, n, C] float64).
  Measured on accel: 3.6 s per deletion per output column at n 3000 (7.2 s for 2 classes), and n - K deletions per K,
  i.e. ~1.55 n deletions per (task, seed) over the three K. The smoke did not finish energy_compress at K 0.2 on
  tabarena_363681 within 25 min (projected ~4.8 h at accel speed). This is the same code and the same definition as
  the masked study; only its cost differs. energy_compress therefore runs as its own jobs (one per K, waiting for the
  core with `--wait-core`) where it is estimated above 20 min.
- Calibration: the accel models are scaled by 0.30 so that 146 epochs per nnknn_ac unit reproduce the recorded 5.11
  fit hours of allcase_fix_20261206_r760 (r760 faster per thread than accel, or heavy units stopped early); the same
  factor is assumed for numpy.
- Result (`jobs.jsonl`): 195 jobs (87 main jobs, 108 energy_compress jobs on 12 tasks), about **121 CPU-h** calibrated
  (about 400 CPU-h at accel speed); longest jobs ~2.3 h (tabarena_363681 main and energy_compress K 0.2, regression
  car / wine energy_compress K 0.2). On a 14-way machine roughly 9 h wall (uncertainty x0.5-x3, i.e. up to ~1.2
  days). energy_compress is about half of the total.
- Declared fallback (`jobs --reduced`, not the default): policies random, bias_current, provenance_only,
  bias_normalized, kcenter, rc_cnn, energy_compress, knn_shapley, loo_value at K 0.2 and 0.5: 159 jobs, ~78 CPU-h
  calibrated. It cuts stratified, coverage_reachability, crr, bbnr, enn and K 0.75. Units are identical in both
  scopes, so the reduced scope can be completed to the full one later without retraining anything.
- Memory: evaluation chunks of [512, n, D] float32, the baselines' [n, n] float64 arrays and energy_compress's
  [n, n, C] float64 arrays; job estimate (1 + 4*512*n*D*4 B + 12*n^2*8 B + 8*n^2*C*8 B) x 1.5, at most 9 GB.
  Measured peak RSS on accel, tabarena_363681 (n 3000, D 120, 2 classes): 3.2 GB (core, 11 policies and part of
  energy_compress), 2.3 GB (knn_shapley, loo_value). The REVISE job's 18 GB came from its exact raw-distance
  detectors, which RETAIN does not use.

## 5. Known limits

- The comparison is masked pipeline vs all-case pipeline: the two cores differ in the top-k mask AND in their
  hyper-parameters (confirm_final masked winners vs review_gridallcase all-case winners). It answers "does RETAIN
  behave the same on the paper's all-case core", not "what does the mask alone do".
- Under all-case retrieval almost every case is "retrieved" (weight > 1e-6) by almost every training query, so the
  evidence gate of `provenance_only` (count >= 2, mass >= 0.1) is effectively always passed (smoke: 100% evidenced).
  Q becomes an activation-weighted success ratio over all queries. Kept as defined: same code, same thresholds.
- rc_cnn / crr / bbnr call a case retrieved when its weight > 0.05 (masked: only top-k cases can be > 0); with a soft
  all-case softmax fewer cases pass 0.05 and some queries reach none. knn_shapley uses K = the winner's top_k, which
  the all-case core otherwise ignores. Same code and settings as the masked study.
- Seeds 30-32 were evaluation folds of the 2026-11-24 review; they are not fresh.
- The all-case cores are new units (seeds 30-32 were never trained for nnknn_ac); they are not the recorded
  seed-50-52 nnknn_ac units.
- Module versions: the job runs the committed code of r760 (2b78076 or later). In this worktree
  `model/t1/retention.py`, `maintenance.py`, `provenance.py`, `records.py` carry uncommitted edits by another author;
  for our settings they change nothing numerically (bool K rejected, bias_source validated, the learned distance
  matrix skipped for policies other than kcenter when boundary protection is 0, a delta_from_init shortcut that
  bias_source current does not use, a new `records.split_digest`). The driver relies on the committed behaviour.
- Not verified locally: a full-size run (only 2-epoch smokes), r760 timing and memory, the masked dump on r760.
