# native_baselines_20261208: CatBoost, TabM and ModernNCA with their native input handling

Status: **exploratory, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a PI
decision. Declared 2026-12-08 before any unit of this study was run; no result is known.

Why: `configs/t1/prep_20261208/DECLARATION.md` (section 1b) established that our recorded CatBoost, TabM and ModernNCA
receive the same standardised + one-hot matrix as NN-kNN: CatBoost gets no `cat_features` (its ordered target
statistics are never used), TabM gets no quantile transform, no piecewise-linear embeddings and no categorical
cardinalities, ModernNCA no quantile transform. A tabular-DL reviewer can reject a main table whose strongest baselines
run without their native input handling. This study re-runs those three families with their native recipe and
**changes nothing else**: same tasks, splits, development and evaluation seeds, candidate grids, screen / refit /
finalist budget, early-stopping rule, optimiser, batch size, threads.

Code: `model/t1/native_baselines.py` (inputs, fits, predictions), `tools/t1_native_baselines.py` (configs, job
runner, summary, job list), tests `tests/test_t1_native_baselines_20261208.py`. No shared file is edited:
`tools/t1_grid_search.py` is imported (split loader, trial config, trial record, ranking, metrics), not changed;
`tools/t1_run.py`, `model/nnknn_model.py`, `model/common/core.py` and Table 1 code are not touched.

## Primary table (declared before any unit ran, 2026-12-08; exploratory, our choice, not a PI decision)

The primary rank set is `R29_F=pairrf_both` (recorded and native families side by side). There is no per-family choice
between the recorded and the native variant after seeing results. The other three rank sets (`pairrf`, `pairrf_native`,
`pairrf_native_cb_tabm`) are secondary.

## 1. Families

| family | replaces | numeric columns | categorical columns | tasks |
|---|---|---|---|---|
| `catboost_native` | `catboost` | raw values of the loaded frame, unscaled; missing values left as NaN (CatBoost `nan_mode` Min, its default) | every non-numeric column (data.py's rule: pandas number dtype = numeric) passed as a CatBoost categorical feature (`cat_features`), values as strings, a missing value as its own category `"__nan__"`; CatBoost's own ordered target statistics / CTRs and `one_hot_max_size` defaults apply | 29 |
| `tabm_native` | `tabm` | mean imputation (training rows); columns constant on the training rows dropped; `QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n_train // 30, 1000), 10), subsample=1e9, random_state=seed)` fitted on the training rows plus Gaussian noise of std `1e-3 / max(std, 1e-3)` per column (rtdl `lib/data.py`, noise stream `SeedSequence([seed, 0x5154])` as in prep_20261208; the rows themselves are transformed without noise); then `rtdl_num_embeddings.PiecewiseLinearEmbeddings(compute_bins(x_train, n_bins=min(48, n_train - 1)), d_embedding=16, activation=False, version="B")` (installed: `rtdl_num_embeddings` 0.0.12; the TabM example's quantile-bin PLE) passed to `TabM.make(num_embeddings=...)` | integer codes passed with `cat_cardinalities` (TabM one-hot encodes them itself): the training categories in sorted order, a missing value as its own category, one spare code (cardinality = training categories + 1) for a category first seen in validation / test | 29 |
| `modernnca_q` (optional arm) | `modernnca` | the same quantile transform on the leading (standardised) numeric columns; a quantile transform is invariant to the earlier affine standardisation, the noise is then 1e-3 (std 1) | the one-hot block unchanged (as recorded) | 28: not `tabarena_363702` (no numeric column: it would equal the recorded `modernnca`; the rank tables take the recorded cell there) |

Regression targets are standardised with the training mean / std in every family (make_splits already does it, as in
the TabM recipe). Classification probabilities are over all classes of the task (`catboost_native` expands CatBoost's
probabilities with zeros for a class absent from the training rows; the recorded `catboost` did not need it on these
splits).

### Unchanged from the recorded families (so that only the input handling differs)

- CatBoost: `CatBoostClassifier` / `CatBoostRegressor(**candidate, random_seed=seed, thread_count=1, verbose=False)`,
  `fit(train, eval_set=validation, early_stopping_rounds=patience)` (best iteration kept), grid depth {4, 8} x
  learning_rate {0.03, 0.1} x l2_leaf_reg {1, 5} x random_strength {0, 1} x iterations {300, 600}.
- TabM: `TabM.make` defaults for everything not in the grid (arch `tabm`, dropout 0.1, ReLU; with `num_embeddings`
  set, `TabM.make` itself switches `start_scaling_init` to `normal`, as the package intends), grid d_block {64, 128} x
  n_blocks {1, 2} x lr {0.001, 0.003} x weight_decay {0, 0.001} x k {8, 16}; Adam(lr, weight_decay), batches of 64
  from a seeded permutation, every head trained on the full loss (no averaging), validation log loss / MSE after each
  epoch, best state kept, stop when `bad > patience`, prediction = mean of the heads' softmax (classification) or of
  the heads (regression). This is the loop of `tools/t1_grid_search.fit_candidate`, copied line for line into
  `native_baselines.fit_tabm`, with only the model call changed to `model(x_num, x_cat)`.
- ModernNCA: the vendored TALENT model and training (`model/t1/modernnca_baseline.py`, every deviation of
  `configs/t1/baselines_20261130/DECLARATION.md` holds), the recorded 32-point grid.

### Not reproduced (declared)

- TabM: the official recipe uses AdamW, batch 256, up to 100+ epochs with patience 16 and `tabm-mini` with
  embeddings as its best variant, and a separate path for binary features; we keep the recorded optimiser / batch /
  budget / arch for every TabM candidate and quantile-transform binary numeric columns too (they then get a single
  PLE bin, which equals min-max scaling; rtdl warns about it). PLE bins are quantile bins (not target-aware tree
  bins); the PLE's learnable layers are trained jointly as in the package.
- CatBoost: default `one_hot_max_size`, CTR types and priors (the package's defaults, not tuned); `border_count` 254.
- Missing numeric values for TabM: mean imputation (rtdl's `num_nan_policy` mean), no missing-indicator column.
- The recorded legacy `catboost` / `tabm` winners were selected by `grid_full_20261009` (an earlier run of the same
  grid, legacy tasks) and `baselines_r760/grid_transfer_<family>` (transfer) and re-evaluated on seeds 50-52 by
  `handoff_allcaseF_r760` / `baselines_r760/eval50`; the native families select and evaluate in one job. Selection
  uses the same development seeds 20, 21, the same splits and the same rule (`tools/t1_grid_search.rank_candidates`).

### Tasks without a categorical column: run, not "not applicable"

18 tasks have no categorical column: the 14 array-loaded legacy tasks, `body_fat` (an all-numeric frame), and
`tabarena_363625`, `363705`, `363693`. There
`catboost_native` differs from the recorded `catboost` only by the per-column affine standardisation and, where the raw
frame has missing numeric values, by NaN handling (CatBoost's NaN path instead of mean imputation). CatBoost's
quantisation borders are order-based, so up to float32 rounding the standardisation changes nothing. We **run** these
tasks anyway (our choice): they cost about 0.5 CPU-h in total, a "not applicable" label would rest on an invariance we
could not check for every task on accel (no OpenML cache here, so missing-value counts of the TabArena tasks are
unknown), and the 18 numeric-only rows then measure how far a re-run of an unchanged recipe moves (selection noise,
float rounding, host) — the yardstick for the 11 categorical rows. `tabm_native` and `modernnca_q` change the numeric
inputs on every task with a numeric column, so they apply to all of them. Every evaluation unit records its inputs
(`native_inputs`: numeric / categorical column counts, training levels per categorical column, missing values in the
training rows, dropped constant columns, cardinalities), and the summary prints them (`inputs.csv`).

Categorical tasks (11, from the recorded `d_num` per task in `configs/t1/baselines_20261130/DECLARATION.md`):
`363614`, `363626`, `student_performance`, `363675` (legacy) and `363702`, `363704`, `363681`, `363623`, `363711`,
`363686`, `363631` (transfer). The summary checks this list against the units' own records and flags a disagreement.

## 2. Tuning budget of every family in the main table (seeds 50-52, the 29 tasks)

| family | candidates | screen (dev seeds 20, 21) | finalists, refit | evaluation | selection criterion | inputs |
|---|---|---|---|---|---|---|
| NN-kNN all-case core (F retrieval of the main table; `nnknn_ac`) | 32 (representation raw/mlp x lr_case 0.001/0.01 x glocal_fw_set_num 1/4 x tau 0.25/0.5/1/2; top_k 10) | 150 epochs / patience 30 | 3, 600 / 60 | 300 / 40 (F's schedule) | dev validation error (tie: loss) | standardised + one-hot |
| NN-kNN + pair-RF (main-table column `pairrf_F`) | the core above + 4 adapter settings (leaf 5 / 20 x mode res / ren, `local_pair_random_forest` 64 trees, depth 12, K = 10) | - | - | chosen on each evaluation seed's validation rows (no test row) | validation error | the core's representation |
| kNN | 32 (n_neighbors 8 values x weights 2 x p 2) | 60 / 15 (epochs ignored) | 3 | refit 300 / 40 (ignored) | same | standardised + one-hot |
| MLP | 32 (width 64/128 x layers 1/2 x lr 0.001/0.003 x weight_decay 0/0.001 x dropout 0/0.1) | 60 / 15 | 3, 300 / 40 | 300 / 40 | same | standardised + one-hot |
| CatBoost (recorded) | 32 (grid above) | 60 / 15 (early_stopping_rounds = patience) | 3, 300 / 40 | 300 / 40 | same | standardised + one-hot |
| **CatBoost (native)** | the same 32 | the same | the same | the same | same | raw numerics + NaN, `cat_features` |
| TabM (recorded) | 32 (grid above) | 60 / 15 | 3, 300 / 40 | 300 / 40 | same | standardised + one-hot as numerics |
| **TabM (native)** | the same 32 | the same | the same | the same | same | quantile-normal + PLE, `cat_cardinalities` |
| RF | 32 (max_features 4 x min_samples_leaf 4 x min_samples_split 2; at most 24 distinct) | 60 / 15 (ignored) | 3 | - | same | standardised + one-hot |
| Linear | 32 (C 16 x class_weight 2; Ridge alpha 32) | ignored | 3 | - | same | standardised + one-hot |
| ModernNCA (recorded) | 32 (dim x n_blocks x dropout x lr x sample_rate) | 60 / 15 | 3, 300 / 40 | 300 / 40 | same | standardised + one-hot, PLR-lite on numerics |
| **ModernNCA (quantile)** | the same 32 | the same | the same | the same | same | quantile-normal numerics, one-hot |
| TabPFN v2 (24 tasks, not in R29) | 1 (fixed checkpoint, no tuning) | - | - | - | - | standardised + one-hot |

The NN-kNN core had the longest screen and refit (150/30, 600/60) of all families: the baselines' budget is the
smaller one, as recorded; the native families keep the baselines' budget so that only the inputs change.

## 3. Runs and records

- Study **`native_baselines_20261208`** (no host suffix: the jobs are self-contained and may run on several hosts;
  units from another host must be copied into r760's `runs/t1/native_baselines_20261208/` before the summary).
- Configs: `legacy_classification.yaml` (9), `legacy_regression.yaml` (11), `transfer_classification.yaml` (5),
  `transfer_regression.yaml` (4), generated by `tools/t1_native_baselines.py configs` (`--check` compares): datasets,
  splits and budget copied from `configs/t1/baselines_20261130/` (themselves verbatim copies of the source grids),
  catboost / tabm grids from `grid_search_20261009.yaml` / `grid_transfer_20261013.yaml`, modernnca grid from
  `baselines_20261130` (tested).
- One job per (config, task, family): `tools/t1_native_baselines.py run configs/t1/native_baselines_20261208/<config>.yaml
  --only-dataset <name> --only-family <family> --study native_baselines_20261208 --out
  results/t1/native_baselines_20261208/grid` (86 jobs = 29 x 3 - 1). Units:
  `runs/t1/native_baselines_20261208/<task>/<family>/{screen,refit,evaluation}/<candidate>/s<seed>`, the grid's layout
  and trial record (`trial`, `final/*`, validation / test predictions, `data`), plus `native_recipe` and
  `native_inputs` in the trial row and the recipe in the unit config (a unit complete with another recipe is refused).
  `model` state: `{"format": "joblib", "bytes": ...}` of the whole native model (inputs + fitted model); reload with
  `tools.t1_grid_search.trial_model(path)`, predict with `native_baselines.predict(model, X, frame)` (the raw rows from
  `native_baselines.raw_view`). Event paths stay more than 20 characters below 240 under `/mnt/largedata/NN-KNN/runs`
  (tested). A complete unit is never refitted; a failed one is refitted on the next run; `job.json` refuses a resume
  under another configuration, family or recipe; a job exits non-zero on an unknown task or family, on
  modernnca_q x 363702, or when a trial failed.
- Same split: the raw rows come from `model.t1.data._load_raw` and make_splits' recorded `split_indices`;
  `raw_view` refits data.py's own transformer on the raw training rows and requires it to reproduce make_splits'
  training, validation and test tensors (|d| <= 1e-4), else the trial fails. The summary also requires every native
  unit's `split_indices_sha256` and `n_test` to equal the recorded methods' per (task, seed) (`t1_paper_main_table.build`).
- The fit sees training and validation rows only (the test frame is removed before the fit); the winner is frozen in
  `selection.json` before any test prediction.

## 4. Summary (`tools/t1_native_baselines.py summarize --study native_baselines_20261208`)

Reads this study's evaluation (and refit) units from runs/ and the recorded methods from the main-table dump
(`results/t1/paper_main_table/units.jsonl`, the dump `tools/t1_small_checks.py maintable` uses; every used line is
checked against runs/ by its cache key: a stale or missing line stops the summary). Writes
`results/t1/native_baselines_20261208/summary/` (`summary.md`, `pairwise_primary.csv`, `pairwise_pairrf.csv`,
`ranks.csv`, `cells.csv`, `inputs.csv`, `completeness.csv`, `summary.json`); exits 2 when a unit is missing, a refit
ranking does not pick the evaluated candidate, or a recorded cell is incomplete (`summary.md` then starts with
INCOMPLETE STUDY).

- Errors as the main table: classification 1 - accuracy from integer wrong counts, regression RMSE of the standardised
  target; 3-seed means.
- **Primary**: each native family vs its recorded counterpart (`catboost_native` vs `catboost`, `tabm_native` vs
  `tabm`, `modernnca_q` vs `modernnca`): W/T/L (classification ties exact on wrong counts, regression |d| <= 1e-9), GMR
  (eps 0.5 / n_test for classification), two-sided Wilcoxon over per-task mean log ratios, **Holm over the 3 families
  within each scope**. Scopes: all, classification, regression, legacy, transfer, categorical (11), numeric_only (18),
  and all / classification / categorical without zebra and zebra_special.
- **Mean ranks** (`t1_paper_main_table.ranks`, Friedman p), with NN-kNN + pair-RF (recorded `pairrf_F`) in place of
  NN-kNN F, TabPFN left out (R29): `R29_F=pairrf` (the main table's set, recorded baselines; reproduces its 3.57),
  `R29_F=pairrf_native` (CatBoost, TabM, ModernNCA replaced by the native families), `R29_F=pairrf_native_cb_tabm`
  (only CatBoost and TabM replaced), `R29_F=pairrf_both` (recorded and native side by side), each also `_no_zebra`.
- Secondary: NN-kNN + pair-RF vs each method of the native rank set (Holm within scope).
- `modernnca_q` on `tabarena_363702` takes the recorded `modernnca` cell (declared not applicable); it then ties.
- No family or setting is selected on the evaluation seeds; the native recipes are fixed above.

## 5. Running, hosts and cost

Launching is reserved for the experiment-runner agent or the human. Job list:
`python tools/t1_native_baselines.py jobs --out <dir>/jobs_r760_1.jsonl` (phase 1: the 86 training jobs, independent,
longest first) and `--phase 2 --out <dir>/jobs_r760_2.jsonl` (the summary; start it after every phase-1 job has ended
and the main-table dump is current).

- **CPU only, one thread per job.** The recorded `tabm` ran on CPU: `tools/t1_grid_search.fit_candidate` never moves a
  model to a device and the grid sets `NNKNN_DEVICE=cpu` and one torch thread; the native families do the same. No GPU.
- **Other hosts.** Every job needs only the code (this commit's files), the datasets and, for TabArena tasks, the
  OpenML cache; no unit of another study. All jobs are safe on xps8960 (`/home/haotang/NN-KNN`) and q-lab
  (`/home/user1/NN-KNN`) as far as memory goes (estimated peak <= 4 GB per job; on q-lab run at most 3 at a time,
  given the earlier 18 GB OOM). 16 of the 20 legacy tasks need only the local datasets; the 4 legacy TabArena tasks (363614, 363626,
  363625, 363675) and the 9 transfer tasks need the OpenML cache on that host (not verified for q-lab /
  xps8960). The units must be copied to r760's run root before phase 2, which runs on r760 only (it needs the main-table
  dump and the recorded units).
- **Estimate (how):** accel probes on 2026-12-08 (Xeon E5620, one thread, one screen trial at the grid's most expensive
  point): `tabm_native` car 118 s for 60 epochs (3977 training rows, 7 numeric), digits 90 s / 56 epochs (1077 rows,
  61 numeric), student_performance 18 s / 46 epochs; `catboost_native` (depth 8, 600 iterations) car 2.1 s, digits
  28.7 s, student_performance 2.9 s; `modernnca_q` student_performance 15.5 s; peak RSS 1.05 GB. A TabM job is
  64 screens of about 45 epochs plus 9 refit / evaluation fits of about 110 epochs; epoch time scaled by training rows
  (+ validation rows / 3) and input width (fitted to the probes); CatBoost per trial from the same probes scaled by
  rows, columns and classes; ModernNCA job hours from the baselines_20261130 declaration (central figures, unchanged by
  the quantile transform). Accel times are divided by 3 for r760 (earlier accel estimates ran 3-10x high there, so
  these are upper-side figures). TabArena sizes are approximate (no OpenML cache on accel).
  Result: **about 36 CPU-h on r760** (modernnca_q about 21, tabm_native about 14, catboost_native under 1), the longest
  job about 6 h (`tabarena_363705` modernnca_q), then about 3.6 h (363705 tabm_native), 2.5 h (car modernnca_q);
  peak about 1-4 GB per job (4 GB declared for tasks with >= 2000 training or validation rows).

## Known limits

- Grid-tuned recipes, not the packages' published tuning (TabM: TPE over a wider space with AdamW; CatBoost: tuned
  CTR settings in some benchmarks); the point is the same budget as every other family, with native inputs.
- PLE uses 48 quantile bins whatever the task size (rtdl default), capped at n_train - 1.
- A null result on the numeric-only tasks is expected for `catboost_native`; the claim about native categorical
  handling rests on the 11 categorical tasks (small n for a Wilcoxon test).
- The summary needs the main-table dump with pair-RF lines (`dump --include-pairrf`) current on r760.
