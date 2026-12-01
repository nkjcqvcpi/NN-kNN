# Comparison baselines 2026-11-30: RandomForest, linear models and ModernNCA (declared by us)

Status: **exploratory, our choice, not a PI decision.** Every value below (families, grids, budgets, deviations) is
exploratory, our choice, not a PI decision; nothing here is confirmatory.

## What and why

Three opt-in comparison families of the T1 baselines grid (`tools/t1_grid_search.py`), run on the 29 F-group tasks
with the splits and seeds of the recorded F-group baselines:

| family | model | why |
|---|---|---|
| `rf` | scikit-learn `RandomForestClassifier` / `RandomForestRegressor` | classical baseline, among the most frequent in IJCAI tabular papers (literature survey 2026-11-30) |
| `linear` | `LogisticRegression` (classification) / `Ridge` (regression) | classical baseline, among the most frequent in IJCAI tabular papers |
| `modernnca` | ModernNCA (Ye, Yin, Zhan, ICLR 2025), vendored from TALENT | one retrieval-based deep tabular model, the closest published relative of a retrieval model such as NN-kNN |

They join the families already recorded for these tasks (kNN, MLP, CatBoost, TabM; TabPFN v2 in
`../handoff_20261126/p4-baselines-stress/`). No Table 1 code path imports them.

## Protocol (the same validation-selected protocol as kNN / MLP / CatBoost / TabM)

| item | value |
|---|---|
| selection | `grid` (the default): every candidate screened on development seeds 20, 21 (screen epochs/patience of the source grid: 60/15), the 3 best by mean validation error (tie: mean validation loss) refitted on seeds 20, 21 (refit 300/40), the best refit frozen in `selection.json` before any test prediction, then evaluated on seeds 50, 51, 52 |
| candidates | 32 per family; per task and family 64 screen + 6 refit + 3 evaluation trials |
| threads | `torch_threads` 1; scikit-learn `n_jobs=1` (RF) and BLAS/OpenMP pools limited to 1 thread with `threadpoolctl` around every RF/linear fit and prediction |
| inputs | the grid's own preprocessed splits (train-fitted mean imputation and standardisation of numeric columns, most-frequent imputation and one-hot encoding of categorical columns; regression targets standardised with the training mean/std): the same tensors every other family sees. A fit receives only the training and validation rows (`fit_candidate`); the validation rows are only scored (early stopping, selection) |
| probabilities | over all classes of the task: RF and logistic regression probabilities are expanded with `tabpfn_baseline.expand_proba` (a class absent from the training rows gets 0), ModernNCA uses all C classes as its one-hot label space |
| configs | `legacy_classification.yaml` (9 tasks), `legacy_regression.yaml` (11), `transfer_classification.yaml` (5), `transfer_regression.yaml` (4): one per source grid and task type, because the `linear` grid differs between task types and a grid block serves every task of a config. One task type per config also makes `--only-dataset wine` unambiguous |

### Grids

| family | grid (32 candidates) | fixed |
|---|---|---|
| `rf` | `max_features` [sqrt, 0.33, 0.5, 1.0] x `min_samples_leaf` [1, 2, 5, 10] x `min_samples_split` [2, 8] | `n_estimators` 300, `random_state` = trial seed, `n_jobs` 1, library defaults otherwise (gini / squared error, bootstrap) |
| `linear`, classification | `C` = 16 values log-spaced 1e-3 .. 1e3 x `class_weight` [null, balanced] | lbfgs, L2 (`l1_ratio` 0: scikit-learn 1.9 deprecates `penalty`), `max_iter` 2000, intercept |
| `linear`, regression | `alpha` = 32 values log-spaced 1e-4 .. 1e4 | `Ridge` defaults (intercept, solver auto) |
| `modernnca` | `dim` [128, 512] x `n_blocks` [0, 1] x `dropout` [0.1, 0.3] x `lr` [0.01, 0.001] x `sample_rate` [0.3, 0.5] | `d_block` 512, `weight_decay` 2e-4, `temperature` 1, PLR-lite `n_frequencies` 77, `frequency_scale` 0.04431360576139521, `d_embedding` 34 (official defaults) |

**RF: at most 24 distinct models.** The RF grid has 32 candidate ids but never more than 24 distinct forests, and
fewer on low-dimensional tasks. With `min_samples_leaf` 5 or 10, `min_samples_split` 2 and 8 grow identical trees:
scikit-learn makes a node with fewer than `2 * min_samples_leaf` rows a leaf before it checks `min_samples_split`.
The effective split threshold is `max(min_samples_split, 2 * min_samples_leaf)`, so only leaf 1 and leaf 2 give two
different forests. `max_features` values also collapse when there are few columns. scikit-learn resolves them to
`max(1, int(f * n_features))` and `max(1, int(sqrt(n_features)))`, so on zebra and zebra_special (2 columns) sqrt,
0.33 and 0.5 all give one column. That leaves 24 distinct models on 16 tasks, 18 on 11 tasks (iris, balance,
energy_efficiency, airfoil, abalone, body_fat, diabets, car, wine (reg), 363625, 363675) and 12 on zebra and
zebra_special. Identical candidates tie on validation error and loss, and the tie goes to the candidate id, so two or
three of the 3 finalists can be the same model. That wastes refits and narrows the choice among finalists. It is not
leakage. The grid is kept as the task prescribed it: replacing `min_samples_split` with a knob that never duplicates
(for example `bootstrap`) needs the spec owner's agreement. Tested (`test_rf_grid_holds_at_most_24_distinct_models`).

The Ridge grid has no second knob: a candidate second knob must change predictions, and none of the obvious ones
does here. The grid already standardises the target and the numeric features on the training rows, so a
"target_transform: none | standardize" switch would be a no-op, and so would feature standardisation. With centred
data the intercept is about zero, so `fit_intercept` is not a real choice either. The 32 candidates are therefore 32
values of `alpha` (the fallback the task named). Every ModernNCA grid value lies inside the official search space
(TALENT `configs/opt_space/modernNCA.json`), and the fixed values are the official defaults
(`configs/default/modernNCA.json`).

## ModernNCA: source and every deviation from the official protocol

Code: `model/t1/modernnca_baseline.py`. It is vendored from https://github.com/LAMDA-Tabular/TALENT at commit
`39b54024902955e51063a34bce17d514cd68ff42` (fetched 2026-11-30) and was not installed. Source files:

- `TALENT/model/models/modernNCA.py`: `MLP_Block`, `ModernNCA`
- `TALENT/model/lib/tabr/utils.py`: `PeriodicEmbeddings`, `PLREmbeddings` (lite)
- `TALENT/model/methods/modernNCA.py`: training and evaluation steps
- `TALENT/configs/default/modernNCA.json` and `TALENT/configs/opt_space/modernNCA.json`

What is kept exactly:

- **Network.** Linear encoder over PLR-lite embeddings, optionally followed by MLP blocks (BatchNorm, Linear, ReLU,
  Dropout, Linear, with no skip connection, as in the source) and a final BatchNorm.
- **Which columns get embeddings.** As in TALENT (`cat_policy` tabr_ohe, input `torch.cat([X_num, X_cat])`), the
  PLR-lite embeddings apply to the numeric columns only, and the one-hot columns go to the encoder unchanged:
  `d_in = d_num * d_embedding + (n_features - d_num)`. `model/t1/data.py` puts the numeric columns (numeric dtype in
  the loaded frame) first and the one-hot block of the other columns last. For `modernnca` only, `fit_trial` passes
  their count as `numeric_columns` in the data dict (`tools/t1_grid_search.numeric_column_count`). The function reads
  the raw frame's column types with the same rule and checks them against the training rows: the trailing block must
  hold only 0/1, with exactly one 1 per categorical source column in every row. A mismatch fails the trial. With
  `d_num` 0 (`tabarena_363702`, all 248 columns one-hot) no embedding is used, as in the official code. The other
  families' data dict is unchanged. `d_num` per task at seed 20 (the same at 50): 363614 6 of 83 columns, 363626 7/61,
  student_performance 15/58, 363675 3/11, 363702 0/248, 363704 19/229, 363681 2/120, 363623 15/73, 363711 17/346,
  363686 14/16, 363631 6/26. The other 18 tasks have no categorical column, so `d_num` is every column. Tested
  (`test_modernnca_embeds_the_numeric_columns_only`, the forward check with `d_num` 3, 2 and 0 of 3 columns, and the
  resume test on a frame with a categorical column).
- **Training step.** The candidate pool is the training rows outside the batch. A random subsample of
  `int(len(pool) * sample_rate)` rows is drawn from it with the global torch generator. The batch is then joined in
  front of the candidates, and each row's own distance is set to +inf.
- **Prediction.** The output is `softmax(-euclidean distance / T)` over the candidates, applied to their one-hot labels
  (classification) or to their standardised targets (regression).
- **Losses and optimiser.** Classification uses `nll_loss` on `log(mixture + 1e-7)` and regression uses `mse_loss`.
  The optimiser is AdamW(lr, weight_decay).
- **Evaluation.** Validation and test predictions use the full training set as candidates, in chunks of 1024 query
  rows. The candidates are encoded once per call; the source re-encodes them for every chunk and gets the same values.

Deviations (each one exploratory, our choice, not a PI decision):

| # | official (TALENT) | here | reason |
|---|---|---|---|
| 1 | up to 200 epochs, stop after 20 epochs without improvement of validation accuracy / RMSE, best-validation checkpoint | the grid's budget: screen 60 epochs / patience 15, refit and evaluation 300 / 40, early stopping on the grid's validation loss (log loss / MSE) with `bad > patience`, best state restored | the same budget and criterion as MLP / TabM in this grid |
| 2 | batch size 1024 (`permutation.split`) | **small-N rule**: an epoch splits a random permutation of the N training rows into `max(2, ceil(N / 1024))` near-equal batches (`torch.tensor_split`), i.e. at most 1024 and at most ceil(N/2) rows per batch | with the official batch every training set of at most 1024 rows is one batch: the pool outside the batch is empty, the subsample has 0 rows, the candidates are the batch itself minus each row (leave-one-out), `sample_rate` has no effect and an epoch is a single gradient step. 17 of our 29 tasks have at most 1024 training rows at seed 20 (smallest: zebra, 66). Under the rule every batch leaves at least floor(N/2) rows in the pool (66 rows: 2 batches of 33, a pool of 33, a subsample of 9 or 16), and no batch has a single row (BatchNorm needs 2). Above 2048 rows the batches have 683-1024 rows, close to the official 1024. Valid from N = 4 (N = 14 with `n_blocks` 1 and `sample_rate` 0.3: the subsample must hold 2 rows for BatchNorm; a trial below that fails with a clear error). The official behaviour on a whole-set batch is tested (`test_modernnca_official_behaviour_when_the_batch_is_the_whole_training_set`). The rule also changes what a query sees in training. Its candidates are the other rows of its own batch plus a `sample_rate` fraction of the other batch, about (1 + `sample_rate`) / 2 of N (zebra, 66 rows: 41 with `sample_rate` 0.3, 48 with 0.5). In the official full-batch step they are all N - 1 other rows, and an epoch has two gradient steps instead of one. So the training regime on these 17 tasks is not the official one; test-time candidates are still all N training rows. It was not compared with the official full-batch regime. That regime would also run here with `n_blocks` 1: in torch 2.15, BatchNorm1d in training mode accepts the empty candidate tensor and leaves its running statistics unchanged (checked). |
| 3 | float64 unless `--use_float` | float32 | the grid's tensors; TALENT's own `--use_float` option |
| 4 | categorical missing values as a new category (`cat_nan_policy` new) | most frequent category (the grid's preprocessing) | same inputs as every other family |
| 5 | `d_out` = classes present in the training labels (label encoder) | `d_out` = all C classes of the task; an absent class gets probability 0 | probabilities over all classes, as every family here |
| 6 | Optuna TPE, 100 trials over continuous ranges, metric accuracy / RMSE, 15 seeds | grid of 32 points of the official space, the grid's selection (validation error, tie validation loss), development seeds 20, 21, evaluation seeds 50-52; the PLR knobs, `d_block` and `weight_decay` are held at their official defaults (see Known limits) | the same tuning protocol and evaluation seeds as every other baseline family here |
| 7 | the global torch generator, seeded by TALENT's seed | the global torch generator, seeded with the trial seed at the start of the fit (initialisation, batch permutations, candidate subsamples, dropout), inside `torch.random.fork_rng`: the caller's global generator state is the same after the fit as before it | deterministic for a seed in one process, and no effect on code that runs after it (both tested) |

## Records (state formats; doc sync pending)

Units: `runs/t1/<study>/<task>/<family>/<stage>/<candidate>/s<seed>/`, as for every grid family. The `data` state,
the `trial` record and the arrays are the same as for every other family. On the test stream,
`active_case_count` = the number of training rows for `modernnca` (every training row is a candidate, as for kNN),
and None for `rf` and `linear`.

| family | `model` state | reload |
|---|---|---|
| `rf`, `linear` | `{"format": "joblib", "bytes": uint8 tensor}` (the fitted scikit-learn estimator), as kNN / CatBoost | `tools.t1_grid_search.trial_model(path)` |
| `modernnca` | `{"model_state": state_dict, "info": {...}}`. The state_dict holds the network (`net.*`) and the buffers `candidate_x` / `candidate_y`, which are the trial's training rows and their labels (training rows only, never validation or test rows). `info` holds `spec` (constructor arguments, including `d_num`, the number of leading numeric columns that get PLR embeddings), `best_epoch`, `epochs_run`, `history`, `n_train`, `batches_per_epoch`, `max_batch_rows`, `smallest_subsample`, `candidate_y_dtype` and `source` (repository, commit, files) | `modernnca_baseline.from_state(trial_model(path))`, then `tools.t1_grid_search.prediction(model, "modernnca", X, task)` |

`study.json` records, only when the families are used, `environment.vendored_code.modernnca` (repository, commit,
files) and `environment.baseline_packages.threadpoolctl`.

**Doc sync pending:** `docs/T1_RUN_RECORDS.md` (table at line 27, model state formats) has uncommitted audit edits.
Add the three rows above to it after the audit commit.

## Split identity with the recorded F-group baselines

The guarantee holds per task and seed:

- **Splits are a pure function.** A split is determined by
  `model.t1.data.make_splits(name, task_type, seed, **splits)` together with the shared dataset cache (the same
  `datasets/MANIFEST.sha256` on every host).
- **Inputs are copied verbatim.** Each config copies its dataset entries and its `splits` block verbatim from the
  source grid. The legacy configs take `configs/t1/grid_search_20261009.yaml` (no `max_train`). The transfer
  configs take `configs/t1/grid_transfer_20261013.yaml` (`max_train` 3000). The test
  `test_pack_configs_cover_the_29_f_group_tasks_with_the_source_splits` asserts this, together with the exact set of
  29 tasks (`confirm_final_20261013` minus `regression__tabarena_363697`).
- **Same seed, same split.** Evaluation seeds 50, 51, 52 therefore give exactly the training, validation and test
  rows of the recorded F-group baselines:
  - `handoff_allcaseF_r760` baselines (`legacy_r760`, `legacy_qlab`, `legacy_xps8960`, `transfer_<family>`);
  - `baselines_r760/eval50` for iris, wine (cls), zebra, zebra_special, body_fat, diabets and yacht;
  - the NN-kNN F arms;
  - `handoff_tabpfn_r760`.
- **It is checkable per unit.** Every trial row records `dataset.split_indices_sha256`. A summary can assert equality
  per (task, seed) against those units; the audit's split-digest checks do this.
- **Development seeds match too.** Seeds 20 and 21 are the development seeds of the source grids, so screening sees
  the same validation streams as the recorded kNN / MLP / CatBoost / TabM selections.

Tasks (29):

- **legacy classification:** iris, wine, breast_cancer, balance, digits, zebra, zebra_special, tabarena_363614,
  tabarena_363626;
- **legacy regression:** energy_efficiency, yacht, airfoil, student_performance, abalone, body_fat, diabets, car,
  wine, tabarena_363625, tabarena_363675;
- **transfer classification:** tabarena_363702, 363704, 363681, 363623, 363711;
- **transfer regression:** tabarena_363705, 363686, 363631, 363693.

## Running (r760; launching is reserved for the experiment-runner agent or the human)

- Study: **`baselines_20261130_r760`**.
- One job per config and task:
  `tools/t1_grid_search.py configs/t1/baselines_20261130/<config>.yaml --only-dataset <name> --workers 1 --study baselines_20261130_r760 --out results/t1/baselines_20261130_r760/<config>/<task>`
- Optional: `--only-family <family>` for one family per job.
- The deepest unit path under `/mnt/largedata/NN-KNN/runs` stays more than 20 characters below the 240-character
  event-path limit (tested).
- No new package. scikit-learn, threadpoolctl and torch are already in the shared venv; ModernNCA is vendored code.

## CPU cost (measured on accel, one thread)

Measured 2026-11-30 on accel: an Intel Xeon E5620 from 2010, one torch/BLAS thread, at most two probes at a time (the re-measurement after the numeric-columns fix: up to five single-thread processes at a time on the 16 cores).
r760 (Xeon Silver 4509Y) was not measured; it is expected to be faster per thread. A screen trial is seed 20 at
60 epochs / patience 15 with early stopping, and its time includes the validation scoring of every epoch.

ModernNCA was measured again after the numeric-columns fix ("Which columns get embeddings" above). The fix changes
the model, and so the cost, only on the 11 tasks with categorical columns. Diamonds (`tabarena_363631`) has 6
numeric columns and a 20-column one-hot block; car has 7 numeric columns, so its model is unchanged and its earlier
timings stand. `tabarena_363704` was timed as well, because it was the most expensive task before the fix.

| what | seconds per trial |
|---|---|
| ModernNCA screen trial, diamonds `tabarena_363631` (3000 training rows capped, 8990 validation, 26 columns, `d_num` 6) | dim 512 / n_blocks 1 / sample_rate 0.5 / lr 0.001: **288 s** (40 epochs, best 24); dim 128 / n_blocks 0 / sample_rate 0.3 / lr 0.01: **442 s** (60 epochs, the full screen budget, best 59). Before the fix: 242 s (27 epochs) and 227 s (20 epochs) |
| ModernNCA screen trial, `tabarena_363704` (2212 training rows, 229 columns, `d_num` 19) | the same two candidates: **75 s** (22 epochs, best 6) and **23 s** (21 epochs, best 5) |
| ModernNCA screen trial, `regression__car` (3977 training rows, 7 columns, no categorical column) | the same two candidates: **210 s** (36 epochs, best 20) and **684 s** (45 epochs, best 29), measured before the fix; this model is unchanged |
| RF screen trial (fit + validation prediction) | diamonds **6.4 s** (`max_features` 1.0, leaf 1) / **1.5 s** (sqrt, leaf 10); car **4.1 s** / **1.2 s**; the slowest task (`tabarena_363705`, 81 columns) **47 s** / 4 s |
| linear trial | at most **1.1 s** (`tabarena_363704`, C = 1000), mostly below 0.1 s |

**Why lr 0.01 epochs are slower.** An epoch with lr 0.01 takes up to about 3x longer than one with lr 0.001 (car:
15 vs 6 s). A likely cause is that the PLR frequencies grow and cos/sin of large arguments is slower: about 4.5x
in a microbenchmark on this CPU.

**Per-epoch probe over all 29 tasks.** First 3 epochs (lr 0.01), up to four probes in parallel. The 11 tasks with
categorical columns were probed again after the fix, with car as a control (8.37 / 4.80 s per epoch, against
8.55 / 4.93 before). Summed over the 29 tasks, ModernNCA now takes **98 s per epoch for the dim-512 candidate and
35 s for the dim-128 one**, against 160 s and 67 s before the fix. The largest per-epoch costs (dim 512 / dim 128,
seconds) are now:

- `tabarena_363705`: 15.2 / 12.6
- `tabarena_363631`: 9.6 / 4.6
- car: 8.4 / 4.8
- `tabarena_363686`: 8.9 / 2.3
- `tabarena_363693`: 8.7 / 2.1
- wine (reg): 7.4 / 2.1

The one-hot-heavy tasks dropped by 2-30x: `tabarena_363704` 4.3 / 1.0 (before 21.7 / 10.5), 363681 4.7 / 0.9
(18.5 / 8.6), 363702 2.0 / 0.24 (13.5 / 7.3), 363711 2.1 / 0.3 (10.7 / 4.5), 363623 4.8 / 1.0 (10.6 / 3.6).

**Estimate.** 29 tasks x 3 families x (64 screen + 6 refit + 3 evaluation) = 6351 trials.

- **ModernNCA.**
  - Screen trial: a dim-512 screen trial costs 17-30 probe-epochs (central 25), and a dim-128 one costs 23-143
    (central 96). These ratios are the measured diamonds, 363704 and car trials divided by their per-epoch probe.
  - Refit and evaluation trials: each runs about 1.8 screen trials, at its best epoch + 41.
  - Each task and family therefore costs about 64 + 9 x 1.8 = 80 screen-trial equivalents.
  - Total: about **30-90 CPU-h on accel (central about 65)**. Before the fix the same formula gave 48-160, central
    117; the previously declared figure was 70-190, central 120.
- **RF.** About **2 CPU-h**.
- **Linear.** Below **0.1 CPU-h**.

**Scheduling.** Run one job per (config, task, family) with `--only-family`. The longest ModernNCA jobs, single-threaded
on accel at the central ratios, are:

- `tabarena_363705`: about 18 h
- `tabarena_363631` and car: about 7-8 h each
- `tabarena_363686`, 363693 and wine (reg): about 4-5 h each

## Known limits

- The ModernNCA grid is 32 points of a continuous official space, not the official 100-trial TPE search, so its
  numbers are a grid-tuned ModernNCA, not a reproduction of the paper's tables.
- **ModernNCA with default PLR settings.** The grid tunes only `dim`, `n_blocks`, `dropout`, `lr` and `sample_rate`,
  two values each. The official search space (`configs/opt_space/modernNCA.json`) also tunes these knobs, which the
  grid holds at the official defaults:
  - `frequency_scale`: official loguniform 0.005 to 10, fixed at 0.0443. In the PLR and TabR literature this is the
    most sensitive embedding knob.
  - `n_frequencies`: official 16 to 96, fixed at 77.
  - `d_embedding`: official 16 to 64, fixed at 34.
  - `d_block`: official 64 to 1024, fixed at 512.
  - `weight_decay`: official 0 or loguniform 1e-6 to 1e-3, fixed at 2e-4.
  - `n_blocks`: official 0 to 2, grid 0 or 1, so 2 is never tried.
  
  The official default point is one of the 32 candidates, which limits the harm. Still, on a task where the default
  `frequency_scale` is poor, ModernNCA can come out below its tuned published level. Label any comparison with it
  "ModernNCA (grid-tuned, default PLR settings)". Swapping a 2-valued knob for `frequency_scale` (for example 0.0443
  and 1) would keep 32 candidates, but that needs a spec decision.
- RF: at most 24 distinct models of the 32 candidates (see Grids).
- RF and linear ignore the epoch and patience values; they are recorded in each trial's config, as for kNN.
