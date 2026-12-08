# prep_20261208_r760: CatBoost's and TabM's input preprocessing in front of the all-case NN-kNN

Status: **exploratory, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a PI
decision. Declared 2026-12-08 before any unit of this study was run; no result is known.

Owner's order (verbatim): "你尝试一下把CatBoost和TabM的预处理加到nnknn上看会是什么结果" (put CatBoost's and TabM's input
preprocessing in front of NN-kNN and see what happens).

Code: `model/t1/prep_variants.py` (encoders, fit, predict, reload), opt-in families in `tools/t1_grid_search.py`
(`PREP_VARIANTS`; no existing family changes), `tools/t1_prep.py` (config generator, pair-RF driver, summary), tests
`tests/test_t1_prep_20261208.py`. The shared core files (`model/nnknn_model.py`, `model/common/core.py`) are used, not
edited; nothing touches Table 1 or `tools/t1_run.py`.

## 1. Facts established before the design

### (a) What NN-kNN gets today

`model/t1/data.py:make_splits` (the only preprocessing; the grid tool adds none):

- Columns of a pandas number dtype: mean imputation (`SimpleImputer`) then `StandardScaler`, both fitted on the
  training rows. Every other column: most-frequent imputation then `OneHotEncoder(handle_unknown="ignore")`, fitted on
  the training rows. Numeric block first, one-hot block after. Legacy tasks loaded as arrays (all but
  student_performance) are all-numeric: mean imputation + standardisation.
- Targets: classification integer codes; regression standardised with the training mean and std (+1e-8). Transfer
  tasks: at most 3000 training rows (`max_train`).
- The all-case winner's `representation` is either `raw` (19 tasks: the learned per-case glocal feature weights act on
  the input columns directly) or `mlp` (10 tasks: balance, breast_cancer, iris, wine (cls), 363614, 363704, abalone,
  airfoil, 363625, 363631: a small MLP (32, 16) learned jointly with the retrieval maps the input to a 16-dimensional
  space where distances are taken). The MLP is part of the model, not a preprocessing step; no other per-task
  embedding exists.

### (b) What the recorded baselines get

All baseline families of `tools/t1_grid_search.py` (kNN, MLP, CatBoost, TabM, RF, linear, ModernNCA) receive **the
same tensors as NN-kNN** (`fit_candidate` gets `X_train` / `X_val` from `make_splits`; confirmed in
`configs/t1/baselines_20261130/DECLARATION.md`, "inputs"). In particular:

- **CatBoost** (`catboost` 1.2.10 in the venv): fitted on the float matrix with no `cat_features`, so its categorical
  machinery (ordered target statistics / CTRs) is **never used** in our recorded runs: the categorical columns arrive
  as one-hot 0/1 numerics. What it does apply internally: numeric quantisation (`border_count` 254,
  `feature_border_type` GreedyLogSum) and `nan_mode` Min (inert: nothing is missing after imputation). Defaults read
  from the installed package with `get_all_params()` on a toy fit: `one_hot_max_size` 2; `simple_ctr`
  `Borders` (priors 0/1, 0.5/1, 1/1; target borders 1 for binary / regression, 2 for multiclass) and `Counter`;
  `counter_calc_method` SkipTest.
- **TabM** (`tabm` 0.0.3): `TabM.make(n_num_features = all columns, d_out, d_block, n_blocks, k, ...)`: no
  `num_embeddings`, no `cat_cardinalities`, so the one-hot columns are treated as continuous inputs and the numeric
  columns get **no** quantile transform and **no** piecewise-linear embeddings: standardisation only. The official
  recipe (Gorishniy et al.; rtdl `lib/data.py` and the TabM examples) uses a quantile transform to a normal
  distribution (`QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n // 30, 1000), 10),
  subsample=1e9)`, fitted on the training rows with Gaussian noise `1e-3 / max(std, 1e-3)`), optionally
  piecewise-linear embeddings of numeric features (`rtdl_num_embeddings` 0.0.12 is installed: `compute_bins` default
  48 quantile bins, or target-aware bins from decision trees), one-hot or embedded categoricals, standardised
  regression targets (which we do).
- **ModernNCA** (vendored TALENT code): the same standardised matrix; its PLR-lite periodic embeddings apply to the
  leading numeric columns (`numeric_column_count`), the one-hot block goes in unchanged; no quantile transform.

So our recorded CatBoost / TabM / ModernNCA did **not** use their own input preprocessing; the strength of CatBoost
in the main table comes from the boosted trees themselves, not from target statistics.

### (c) What the earlier variants study tried (`configs/t1/nnknn_variants_20261201/`)

`nnknn_emb` (PLE, 8 quantile bins, no quantile transform) and `nnknn_ts` (ordered target statistics, prior weight 1,
appended to the one-hot columns) on the **masked** (top-k) core, untuned, matrix-form distance (spurious non-zero
self-distances). Results (`results/t1/nnknn_variants_20261201_r760/`): emb vs plain 11/3/14, GMR 1.13 (classification
2/3/8, GMR 1.33; regression 9/0/6, GMR 0.98); ts 6/0/5 on the 11 categorical tasks, GMR 1.06; none significant after
Holm. Known flaw of `nnknn_ts`: stored cases carried full-training statistics while training queries carried ordered
ones (a train/test mismatch that also depends on the query's own label). This study avoids each flaw: the all-case
core (the paper model) with its elementwise distance; one encoding per training row used both as stored case and as
training query; target statistics out-of-fold, replacing (not appended to) the one-hot block as CatBoost does; the
quantile transform of the TabM recipe in front of PLE; a temperature re-selection for the two TabM numeric arms.

## 2. Arms (grid families; the core is exactly `nnknn_ac`)

Every arm trains `allcase_fix.fit("nnknn_ac", ...)`, the control's code path, on the encoded rows, with the task's
all-case winner (`configs/t1/handoff_20261126/p1-allcase/allcase_grid_selection.json`), `selection: fixed`, 300 / 40
epochs / patience, evaluation seeds 50, 51, 52, torch threads 1. With an identity encoder the fit equals the control
bit for bit (tested on raw S = 1 and mlp S = 4, both task types).

| arm (family) | numeric columns | categorical columns | tasks |
|---|---|---|---|
| `ac` (control) | standardised (today) | one-hot (today) | recorded `nnknn_ac` units of allcase_fix_20261206_r760; **not retrained** |
| `q` (`nnknn_q`) | quantile transform to normal (TabM recipe) | one-hot | 28 (not 363702: no numeric column) |
| `ple` (`nnknn_ple`) | quantile transform + piecewise-linear encoding, quantile bins | one-hot | 28 |
| `plet` (`nnknn_plet`) | quantile transform + PLE with target-aware (tree) bins | one-hot | 28 |
| `cb` (`nnknn_cb`) | standardised (unchanged, continuous) | CatBoost-style target statistics + counter | 11 with a categorical column |
| `cbq` (`nnknn_cbq`) | quantile transform | CatBoost-style target statistics + counter | 10 (not 363702: there cbq = cb) |
| `q_tau` (`nnknn_q_tau`) | as `q`, tau re-selected | one-hot | 28 |
| `ple_tau` (`nnknn_ple_tau`) | as `ple`, tau re-selected | one-hot | 28 |

Arms that do not apply are **identical to the control** (q / ple / plet / *_tau on 363702, cb on the 18 numeric-only
tasks) or to another arm (cbq on 363702 = cb): they are not configured, are compared only on the tasks where they apply,
and take the control's (or cb's) numbers in the rank tables. Applicability is checked against every recorded unit's
encoder summary (`d_num`, groups, identity flag); a cb unit whose groups all have at most 2 categories is recorded as
`identity` and listed.

### Encoders (fitted on the training rows only)

- **Quantile** (`q`, `ple`, `plet`, `cbq`): scikit-learn `QuantileTransformer(output_distribution="normal",
  n_quantiles=max(min(n_train // 30, 1000), 10), subsample=1e9, random_state=seed)` on the standardised numeric columns
  plus noise of std `1e-3 / max(std, 1e-3)` from `numpy SeedSequence([seed, 0x5154])` (the noise enters the fit only;
  the rows themselves are transformed without noise). A quantile transform is invariant to the earlier affine
  standardisation, so the transform equals the recipe on the raw columns (after data.py's mean imputation, as in
  rtdl). The noise does not: rtdl's std `1e-3 / max(std, 1e-3)` on raw columns becomes a flat 1e-3 after
  standardisation (std 1), which only changes how ties in discrete columns are broken in the fit.
- **PLE, quantile bins** (`ple`): on the quantile-transformed training column, edges = unique quantiles at
  `n_bins + 1` levels (rtdl `compute_bins` rule), `n_bins = clip(128 // d_num, 2, 48)`: 48 is rtdl's default, and the
  numeric block is capped near 128 dimensions because the model keeps per-case weights over every input dimension
  (memory and time are cases x patterns x D; at 48 bins regression car would grow from 7 to 336 columns, about 50x the
  epoch time measured on accel). Width per task: d_num x bins (fewer when a column has few distinct values), e.g. car
  7 x 18, digits 64 x 2, 363705 81 x 2.
- **PLE, tree bins** (`plet`): rtdl `compute_bins` with `tree_kwargs`: per column a `DecisionTreeClassifier` /
  `DecisionTreeRegressor` (standardised target) with `max_leaf_nodes = n_bins` (as above), `min_samples_leaf =
  min(64, max(5, n_train // 50))` (rtdl's example uses 64; scaled down for our small tasks, our choice),
  `min_impurity_decrease = 1e-4`, `random_state = 0`; edges = min, max and every split threshold of the transformed
  training column. As in the official recipe the bins use all training targets (a training row's own label takes
  part in its bins; with at least 5 rows per leaf this is weak; declared).
- **PLE values**: component t = `clip((x - b_{t-1}) / (b_t - b_{t-1}), 0, 1)`: every value in [0, 1], non-decreasing in
  x (tested). Deviation from rtdl: rtdl leaves the first component unbounded below and the last unbounded above; we
  clamp both, so queries outside the training range saturate (a distance should not grow without bound outside the
  case base). A column with one distinct training value becomes one zero column.
- **Target statistics** (`cb`, `cbq`; CatBoost-style): `one_hot_max_size` 2 as CatBoost's default: a categorical
  group with at most 2 training categories keeps its one-hot columns; a larger group is **replaced** by
  `(sum of target vectors in the category + a * prior) / (count + a)`, `a = 1`, prior = mean target vector, plus one
  **Counter** column (category frequency over the training rows; target-free). Target vector: classification with
  C > 2 classes the indicators of classes 0..C-2 (the C-th is redundant), C = 2 the class-1 indicator, regression the
  standardised target (mean target encoding). Unscaled: class frequencies lie in [0, 1] like the one-hot columns they
  replace; the regression statistic is in standardised target units like the numeric columns.

**How stored cases are encoded vs queries.** The training rows are both the stored cases and the training queries
(leave-one-out by case id): each training row has ONE encoding, used in both roles. For the deterministic per-row
encoders (q, ple, plet) every row (training, validation, test, later queries) goes through the same train-fitted
function. For target statistics, training rows get **out-of-fold** statistics: 5 folds dealt from a permutation
seeded by `SeedSequence([seed, 0x7473])`; the sums, counts and prior of a row come from the other 4 folds only, so a
row's own label never enters its own encoding or that of its fold (tested), and leave-one-out therefore removes all of
the query's label from what it is compared with except through other folds' rows, as for any other case. Validation
and test queries get the statistics and prior of all training rows; a category unseen in training gets the prior and
frequency 0. The remaining stored-vs-query difference is the usual cross-fitting one (sklearn `TargetEncoder`), and
it is a mismatch, not an equivalence: a rare category's out-of-fold statistic is noisier than its full-training
statistic, and for a category seen in only one fold it is systematic (stored cases of that category carry the bare
prior, queries of it carry the posterior mean; on a toy the largest gap was 0.085). The tree bins of `plet` also see
each training row's own label (as in rtdl). CatBoost's ordered (permutation)
statistics are not used because a case base keeps one encoding forever: the first rows of each category in a single
permutation would be stored with the bare prior.

**Not reproduced (declared):** CatBoost's three priors (0, 0.5, 1) and target borders (a single prior equal to the
target mean, and the mean target for regression instead of a binarised one), its several permutations and feature
combinations, its 254-border quantisation of numerics (on at most 3000 training rows the borders change a value by
at most one border interval, and unlike a tree a distance is not invariant to such a step, so the cb arm keeps
numerics continuous and standardised; cbq replaces them with the quantile transform instead), its NaN handling
(data.py has already imputed). TabM's learned (trainable) PLE / periodic embeddings are not used: the encoding is
fixed and the NN-kNN weights (raw) or MLP (mlp) learn on top of it. Every encoded input is limited to 1024 columns
(fails loudly above; the largest expected is cb on 363711, at most about 770).

### Temperature re-selection (declared before running)

`q_tau` and `ple_tau`: the TabM numeric arms, applicable on 28 tasks, with `tau` over {0.25, 0.5, 1.0, 2.0} and the
winner's other keys, `selection: grid` with the source grid's settings (screen 60 / 15 on development seeds 20, 21,
3 finalists refitted at 300 / 40, the best by validation frozen in `selection.json`, evaluated on 50, 51, 52) as in
`nnknn_acft`. Reason: a quantile-normal input and a [0, 1] PLE change the distance scale, so the temperature selected
for standardised inputs is not neutral. The control's tau was itself selected on development seeds (all-case grid), so
`*_tau` vs `ac` compares two validation-tuned temperatures; `q_tau` vs `q` and `ple_tau` vs `ple` isolate the
re-selection (reference rows).

## 3. Downstream: pair random-forest adapter

`tools/t1_prep.py pairrf` fits the adapter on each recorded arm unit through `tools/t1_insert_clean.adapter_arm`,
called unchanged: the identical recipe that fitted it on the control (study insert_clean_20261207_r760, arm `full`;
K = 10, Heuzi's `local_pair_random_forest` leaf 5 / 20, leaf x res / ren chosen on validation, test once). The
adapter sees the arm's **encoded** inputs (stored cases = the unit's cases; validation / test rows encoded by the
unit's preprocessor; with `representation: mlp` it sees the 16-dimensional MLP features as for the control). Checks
before anything is fitted: the unit's split digest equals the task's; the reloaded arm reproduces its recorded test
error (classification exactly, regression 1e-5 relative); its preprocessor refitted on the training rows reproduces
the stored cases exactly; the adapter context's retrieval error equals the unit's (insert_clean's 1e-6 parity check).
A missing arm unit fails the job ("never trained here"); a complete adapter unit is never recomputed.

Units: `runs/t1/prep_20261208_r760/<task>/<family>/<stage>/<cid>/s<seed>` (grid) and
`runs/t1/prep_20261208_r760/insclean_v1/<task>/{ctx_<arm>, <arm>_l0, <arm>_l1, <arm>_eval}/s<seed>` (adapter; the
`insclean_v1` folder of the reused code path, whose unit configs carry insert_clean's protocol record; this
declaration applies). Event paths stay more than 20 characters below 240 under `/mnt/largedata/NN-KNN/runs` (tested).

## 4. Summary (`tools/t1_prep.py summarize`; reads runs/ only; writes results/t1/prep_20261208_r760/)

- Errors: classification wrong / n, regression standardised RMSE; `ret` = retrieval only (the grid unit), `rf` = + pair
  RF. Control: `ac_ret` = allcase_fix_20261206_r760 `nnknn_ac` evaluation units, `ac_rf` = insert_clean `full_eval`.
  Split digests must agree per (task, seed) across every unit (else the summary stops).
- Primary: each arm vs the control, retrieval only and + pair RF, over the tasks where the arm applies, through
  `tools/t1_pair_gate.compare`: W/T/L on the 3-seed mean (classification ties exact on integer wrong counts,
  regression |d| <= 1e-9), GMR (0.5 / n classification offset), two-sided Wilcoxon over per-task mean log ratios;
  **Holm within (scope, pipeline) over the 7 arms**. Scopes: all, classification, regression, legacy, transfer
  (prereg groups), no_zebra, categorical (11), numeric_only (18).
- Reference (not corrected): q_tau vs q, ple_tau vs ple, cbq vs cb, cbq vs q; adapter gain per arm (arm_rf vs
  arm_ret, and ac); descriptive `all_filled` rows (all 29 tasks, non-applicable tasks = control).
- **No arm is selected on the evaluation seeds** (declared before launch, 2026-12-08): there is no "best arm" headline.
  Every arm is reported against the control and gets its own rank set; the fixed arms have no development-seed runs,
  so nothing is chosen among them. The only selection inside the study is tau for `q_tau` / `ple_tau`, on development
  seeds 20/21. Any later sentence of the form "preprocessing X reaches rank r" must name the arm and quote its own
  `R29_F=<arm>_rf` set, with all 7 arms' sets alongside.
- Inert cb / cbq units: a cb unit whose groups all have at most 2 categories records `ts_groups` 0 and is then
  bit-identical to the control (cbq is then q). Where every seed of a (task, arm) records `ts_groups` 0, that task is
  excluded from the primary rows of that arm and from the cbq-vs-cb / cbq-vs-q reference rows (listed in
  `completeness.csv` and `summary.json` as `inert_excluded`); it stays in the descriptive `all_filled` rows and the
  rank sets. A unit recording a categorical group on a task declared numeric-only is flagged.
- Completeness: `summarize` writes its files but exits 2 when any unit is missing (also catches a mistyped `--study`);
  `summary.md` then says INCOMPLETE STUDY at the top.
- Control + pair RF: `ac_rf` is insert_clean_20261207_r760 `full_eval` (pair RF on `nnknn_ac`), not the main table's
  `pairrf_F` (handoff_pairrf_r760 on F retrieval), so `R29_F=ac_rf` need not reproduce 3.57; both sets are printed.
- Mean ranks against the recorded CatBoost, TabM, ModernNCA, RF, kNN, MLP, Linear from the main-table dump
  (`results/t1/paper_main_table/units.jsonl`, `tools/t1_paper_main_table.build` / `ranks`, as
  `tools/t1_small_checks.py maintable` reads it): rank set `R29_F=<method>` puts the method in place of NN-kNN (F);
  `R29_F=pairrf (main table)` reproduces the main table's set; `R29_all_rf` ranks every arm + pair RF together.
- Per task: 3-seed means of every method (`per_task.csv`; `summary.md` prints the + pair RF table for all arms).
- Diagnostics per arm (from `allcase_fix_diagnostics` on the encoded test rows): negative effective-weight entries,
  cases with one, pooled collapsed top-1 share, median effective neighbours; encoder widths per unit (`encoders.csv`).

## 5. Running (r760; launching is reserved for the experiment-runner agent or the human)

Generated: `python tools/t1_prep.py configs` (`--check` compares; 29 fixed configs + 28 `__tau` configs).
Job list: one training job per (config, family): `tools/t1_grid_search.py configs/t1/prep_20261208/<task>[__tau].yaml
--only-family <family> --workers 1 --study prep_20261208_r760 --out results/t1/prep_20261208_r760/grid/<task>/<family>`
(105 fixed + 56 tau = 161); then one adapter job per (task, seed, arm): `tools/t1_prep.py pairrf --study
prep_20261208_r760 --tasks <task> --seeds <seed> --arms <arm>` (161 x 3 = 483); then `tools/t1_prep.py summarize
--study prep_20261208_r760`. Dependencies are in the job list (`after`): each adapter job waits for its arm's
training job, the summary waits for all 644 jobs before it. Estimates (scratch job list, method in its generator): about 175 CPU-h training (ple_tau
about half of it), about 104 CPU-h adapters, peak about 7 GB per job; the longest single job (363705 ple_tau) about
17 h estimated.

## Known limits

- No arm is tuned beyond tau: the winner of the standardised input is reused (bins, prior weight, folds fixed by us).
  The control's tau sits at the edge of the re-selection grid {0.25, 0.5, 1, 2} on 13 tasks (6 at 0.25, 7 at 2.0), and
  PLE has 2 bins per feature on wide tasks, so a null result for ple / plet is weak evidence; claims of cause need the
  per-task table and the diagnostics, not the pooled numbers alone.
- The PLE cap (128 dimensions) gives wide tasks only 2 bins per feature (digits, 363705): there PLE is close to a
  median split plus linear pieces.
- cb on a task whose categorical groups all have at most 2 categories equals the control (recorded `identity`).
- Classes and group sizes of the transfer tasks were not loadable on accel (no OpenML cache there); widths in the job
  estimates are upper bounds from the recorded group counts.
