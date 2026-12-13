# sota_gap_20261213_r760: Stage 0 diagnostic probes and Stage 1 arms of the SOTA-gap plan

Status: **exploratory development, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a
PI decision. Declared 2026-12-13 before any unit of this study was run; no result is known. Nothing here is
confirmatory, and no number of this study may be called a win (plan section 4.0, "development contamination").

Plan: `reports/2026-12-13-nnknn-vs-sota-diagnosis.md` (hub `NN-KNN/reports/`), section 3 (hypotheses H1-H11) and
section 4.1 (Stage 0, S0-1 .. S0-12 after the reviewer corrections). Evidence notes: `reports/2026-12-13-sota-notes/`.

Code: `model/t1/sota_gap.py` (pure functions), `tools/t1_sota_gap.py` (`configs`, `run --probe`, `jobs --probe`,
`curves`, `summarize`), tests `tests/test_t1_sota_gap_20261213.py`, the machine-readable plan
`configs/t1/sota_gap_20261213/plan.json` (`configs --check` compares it with the code). Not edited:
`model/nnknn_model.py`, `model/common/core.py`, any Table 1 code path (`tools/*table1*`), any existing family, tool or
unit. The all-case core is `model.t1.allcase_fix` (family `nnknn_ac`) trained through `model.t1.insert_clean.train`
unchanged; the pair forest is Heuzi's local pair random forest through `model.t1.pairwise_training.fit_forest`
unchanged.

## 1. Scope

Implemented, in the plan's priority order: S0-7, S0-11, S0-12, S0-3, S0-4, S0-9, S0-10, S0-2, S0-6.
Not implemented: **S0-8** (case-base size curve; needs the owner's decision to lift the 3000-row cap) and **S0-1**
(ensemble of recorded arms; low priority). S0-5 was merged into S1-4 by the plan.
Stage 1 arms S1-1, S1-4 (with the former S0-5 budget curve) and S1-7 are declared in section 9.

## 2. Seeds, rows, selection

- **Development seeds 20 and 21, validation rows only**, for every probe and every decision. Two probes read test rows
  of the development splits, descriptively only: S0-7 records their test predictions (in no table, read by no rule),
  and S0-12 records the share of test rows equal to a training row and their label disagreement (written as
  `test_dup_*_descriptive_no_rule` columns of `s0_12.csv`, read by no rule).
- **Evaluation seeds 50-52 are run for one declared arm only: S0-7** (TabPFN v2, 8 estimators, raw columns), so the
  target line exists for later declared comparisons. The summary writes those numbers to
  `s0_7_eval_seeds_reference.csv`; no rule reads them. `run` refuses evaluation seeds for every other probe.
- **Selection rows and scoring rows are separate (cross-seed rule):** for an arm with several options (adapter leaf x
  mode, local linear k x ridge, TabPFN context size k, "no adapter"), the option is chosen on seed 21's rows and
  scored on seed 20's rows, and the other way round; both scored values enter the comparison as the two seeds of the
  task. The ranking is error, then loss (log loss or MSE), then the declared option order (`plan.json`). The parent
  arm is re-selected with the same rule on the same rows (never its recorded within-seed choice).
- **Halves:** S0-10's validation-query arm trains its forests on half A of each split's validation rows and is
  selected and scored on half B only, against the parent on half B. Halves: `train_test_split` 50/50 (A = floor(n/2)
  rows), stratified by class when possible, `random_state = seed + 20261213`.
- Every core's early stopping used all validation rows of its split; this touches both arms of every comparison
  equally and is declared.
- The base core's fixed candidate (the task's `allcase_fix_20261206` winner) and the ModernNCA-q winner refitted by
  S0-2 were both selected earlier on the validation rows of the same development seeds that these probes score on.
  Parent and child arms share that contamination, so the comparisons stay fair, but the absolute errors are
  optimistic and are not comparable with evaluation-seed numbers.

## 3. Tasks

All 29 T1 tasks (`configs/t1/allcase_fix_20261206/`, same dataset entries and splits) unless stated. Focus 12:
regression airfoil, yacht, tabarena_363625, car, tabarena_363686, tabarena_363693; classification tabarena_363711,
363702, 363704, 363681, 363623, 363626. Guard 4: classification digits, tabarena_363614; regression wine, abalone.
Family A (smooth low-dimensional regression): airfoil, yacht, 363625, car, 363686, energy_efficiency, body_fat,
363693, diabets. H10 tasks: classification 363681, 363704, 363623.

## 4. Units (run root `runs/t1/sota_gap_20261213_r760/<probe>/<task>/<unit>/s<seed>`)

A complete unit with the same config is read back, never recomputed; the base core is checkpointed and resumes. The
summary reads `runs/` only and writes `results/t1/sota_gap_20261213_r760/`.

| probe | units per (task, seed) | trains |
|---|---|---|
| `base` | `core` (nnknn_ac, the task's fixed allcase_fix winner, 300 / 40, per-epoch `val_error`, `val_wrong`, `val_nll` recorded next to `val_loss`), `ctx` (adapter context, K = 128), `rf_l0`, `rf_l1` (pair forests on the K = 10 truncation), `preds` (validation predictions and scores of the 4 adapter options and of "none") | core, forests |
| `s0_7` | `pfn8` | nothing (in-context) |
| `s0_12` | `dup` | nothing |
| `s0_3` | `ll` | nothing (closed form) |
| `s0_4` | `perm`, `diff` | two difference-only forests |
| `s0_10` | `core_f0` .. `core_f4`, `oof`, `cf_l0`, `cf_l1`, `va_l0`, `va_l1`, `preds` | 5 fold cores, 4 forests |
| `s0_2` | `mnca`, `ctx`, `rf_l0`, `rf_l1`, `preds` | ModernNCA-q refit, 2 forests |
| `s0_6` | `pfnret` | nothing (in-context) |

**Why new development-seed cores.** The recorded `nnknn_ac` units (`allcase_fix_20261206_r760`) exist on seeds
50-52 only (`selection: fixed`, no development seed), and their per-epoch history holds the validation loss but no
validation error (S0-11 needs both). The base cores are new units (new probe, same fixed candidate, splits and
budget); no finished unit is retrained. The recorded `modernnca_q` refit units of `native_baselines_20261208` on seeds
20 / 21 kept no weights (the grid keeps weights for evaluation units only), so S0-2 refits the recorded winner (its
parameters read from the study's evaluation unit config; no test number is read) on the development seeds as a new
unit.

## 5. Probes and decision rules (thresholds: our choice, from the plan)

Error = classification error or regression RMSE in train-standardised units. GMR = geometric mean over tasks of
\( e_A / e_B \) (a 2-seed mean of the log ratio per task; classification adds \( 0.5 / n \), n = scored rows),
\( > 1 \): A worse. W/T/L on the 2-seed mean, classification ties exact on wrong counts, regression \( |d| \le 10^{-9} \)
(`tools/t1_pair_gate.compare`). No significance test (exploratory).

- **S0-7, TabPFN v2 target line (H4, H7).** Package and checkpoints of `model/t1/tabpfn_baseline.py` (pinned version and
  sha256 checked), 8 estimators, `random_state` = split seed, on the GPU (`--device cuda` in the job line; `--device
  cpu` only on an explicit request), raw columns: numeric unscaled with missing values kept, categorical as ordinal codes of the training
  categories (sorted strings, missing = its own category, unseen = missing), passed as categorical indices. Regime
  10,000 training rows, 500 features, 10 classes (car and regression wine, about 3,900 rows, are now inside). All 29
  tasks, seeds 20, 21, 50, 51, 52; validation and test predictions recorded. No keep / drop rule; every later
  TabPFN-referenced rule uses the development numbers of this arm.
- **S0-11, early stopping on loss vs error (H10).** From the base cores' curves: the epoch of minimum validation loss
  (the restored epoch) and of minimum validation error; "drops after" = some epoch after the loss minimum has at least
  one fewer wrong validation row. A task is "yes" when that holds on both development seeds. Rule: "yes" on at least
  2 of the 3 H10 tasks -> H10 before H5 (S1-4 adds error-based stopping or a learned temperature); else H5 stays.
  All classification tasks are listed descriptively. `curves --tasks ..` reports the same for named tasks.
- **S0-12, noise floor, duplicates, skew (H11, H9).** Per split: exact-duplicate groups of the preprocessed training
  rows; floor from groups of at least 2 rows, defined with at least 20 groups: classification leave-one-out majority
  error (ties count half), regression \( \sqrt{\sum_g \sum_i (y_i - \bar y_g)^2 / \sum_g (n_g - 1)} \); validation and
  test rows equal to a training row and their label disagreement; training-target skewness. (a) A focus task whose best
  development error (TabPFN S0-7, ac + pair RF, ac retrieval) is at most 1.10 x its floor moves to the guard set.
  (b) Regression: Spearman \( \rho \) of \( |\text{skew}| \) vs \( \ell = \log(e_{rf4} / e_{TabPFN}) \) (development);
  \( |\rho| \ge 0.5 \) -> a target-transform arm in Stage 1. The signed skew is reported too.
- **S0-3, local linear correction (H2).** On the base core's k heaviest cases with renormalised attention
  \( \tilde w \): \( \hat y = \sum_i \tilde w_i (y_i + \hat\gamma^\top (q - x_i)) = p_{0,k} + \hat\gamma^\top (q - \bar x) \),
  \( \hat\gamma \) the weighted ridge slope of the cases' labels on their representations (centred, intercept
  unpenalised), never the query's label; x, q = the core's standardised representation (`case_z`, `query_z`). Options:
  k in {32, 64, 128} x ridge in {0.001, 0.01, 0.1, 1} plus "none" (`ll`); the same correction added to each pair-RF
  option, plus "none" (`ll_rf`). Parent: `rf4` (ac + pair RF, 4 options). 15 regression tasks; decision on family A.
  Declared deviation from plan section 4.0 (the parent re-selected with the same number of configs): `ll` searches
  13 options and `ll_rf` 49, the parent 4. Selection and scoring rows differ (cross-seed), so the wider search is not
  favoured by construction, but the search sizes are unequal. `ll` is case-based (\( \hat\gamma \) comes only from
  the cases); `ll_rf` inherits the pair RF's direct view of the query ([a, b, a - b]) and is not bypass-free until
  S0-4 passes.
  Rule: either version vs rf4 GMR <= 0.95 -> H2 holds (`nnknn_val` first); both > 0.99 -> local-constant bias is not
  the main cause; else inconclusive.
- **S0-4, case bypass (H6).** Primary: the trained base forest, its mode and the attention weights are kept; each
  validation query's top-10 cases are replaced by 10 training cases drawn uniformly (with replacement; `rand`) or by
  another query's top-10, rank for rank (a derangement; `der`), 5 repeats each; the all-case retrieval keeps the other
  cases and swaps the labels of the replaced ones. Ratio = mean replaced error / original error of the cross-seed chosen
  option on the scoring seed; GMR over the 29 tasks. Rule (on `rand`): <= 1.02 -> bypass (to be stated in the paper;
  Stage 1's value term must pass the same test); >= 1.10 -> the cases matter; else inconclusive. Sanity: the same
  replacement on retrieval only. Secondary arm `pairrf_diff`: a random forest with the same settings on
  \( [a - b, y_c] \) (no query position, not symmetrised: the reverse pair needs the query's label), res / ren as the
  pair forest; reported against rf4 for reference only (it cannot separate bypass from lost position information).
- **S0-9, adapter selection with "no adapter" (H6b).** `rf5` = the 4 options plus "none" (the core's retrieval), vs
  `rf4`, both cross-seed. 29 tasks. Rule: GMR <= 0.99 and no task worse by more than one SD of rf4 (sample SD of its two
  scored seeds) -> the 5-option selection from now on.
- **S0-10, cross-fitted adapter (H6c).** (i) `cf`: 5 fold cores (new units: the same candidate on the training rows
  outside the fold, same validation rows, folds stratified when every class has 5 rows, `random_state = seed +
  20261214`); the training pairs of each training row come from the core that did not see it (top-10 of its cases,
  mapped back to training rows), in the full core's representation; forests applied with the full core unchanged;
  scored on all validation rows vs rf4 on the same rows. (ii) `va_B`: forests on the pairs of the validation half A's
  retrievals by the full core, selected and scored on half B, vs rf4 on half B. Focus 12 + guard 4. Rule: either arm
  GMR <= 0.97, or a regression wrong-direction rate (share of moved validation predictions whose correction has the
  other sign than \( y - p_0 \)) lower than the parent's on the same rows by at least 5 points -> H6c holds (all new
  cores use cross-fitted adapters). `cf` tests H6c only in part: its neighbour sets are out-of-fold, but the query
  features come from the full core, which was trained on the query (in-sample representation); `va_B` covers that.
- **S0-2, reuse on a strong encoder.** `MncaRetriever`: the refitted ModernNCA-q's own rule (softmax of the negative
  Euclidean distance of the encoder outputs over the temperature, every training case; leave-one-out by id for
  training queries) behind `build_context`'s interface; context K = 10, the two forests, 4 options cross-seed
  (`mnca_pairrf`) vs ModernNCA-q itself ("none" of the same unit = its prediction). Focus 12 + guard 4 except
  tabarena_363702 (no numeric column: modernnca_q is not defined there, as in the native study). Rule: GMR <= 0.97 ->
  our reuse still helps on a good encoder; > 0.99 -> no gain. It does not test H1 (plan).
- **S0-6, TabPFN on retrieved cases (H4, hybrid A).** Per validation query, TabPFN v2 (8 estimators, raw columns, as
  S0-7) is fitted on the base core's k heaviest cases (k in {32, 128, 512}, capped at the training size) and predicts
  that query; a one-class or constant-target context predicts that class or value. At most 500 validation rows per
  split (uniform, seeded by the split seed; the S0-7 TabPFN is scored on the same rows). All tasks with an S0-7
  development unit. Rule: `pfnret` (cross-seed over k) vs full-context TabPFN GMR <= 1.00 -> a route to TabPFN exists
  (faithful to the support set only); >= 1.05 -> drop beating TabPFN before the deadline; else inconclusive.

## 6. Jobs and estimated cost (estimates, not measured)

`python tools/t1_sota_gap.py jobs --probe P --out FILE.jsonl` (one file per probe, appended by hand to the r760
supervisor queue when the previous phase has finished): `s0_7` and `s0_12` first (independent); `base`; then `s0_3`,
`s0_4`, `s0_10`, `s0_2` (CPU) and `s0_6` (GPU, after `s0_7` and `base`); then `summary`. CPU probes give one line
per (task, seed). The TabPFN probes `s0_7` and `s0_6` give **one sequential line** each, over all their tasks and
seeds, with `--device cuda`: the supervisor's budget counts CPUs, not GPU memory, so one line per task could start many
TabPFN processes on the shared H100 at once. With one line, at most one TabPFN process uses the GPU at a time, and a
run without a visible GPU stops at start instead of falling back to a one-thread CPU run. Inside that job a failing
(task, seed) is reported and skipped (exit code 1 at the end); finished units are read back on a rerun. If the H100 is
busy, the same `run` command can go through X.A.N.A. to cs-peng-research with `hold_vram` and a stable
idempotency key instead. Before queueing `s0_6`, time one task (`run --probe s0_6 --study S --tasks tabarena_363681
--seeds 20 --device cuda`) and rescale its estimate: TabPFN preprocessing runs single-threaded, so the assumed 0.3 s
per (query, k) fit may be 2-5 times too low.

| probe | jobs | estimate |
|---|---:|---|
| s0_7 | 1 (sequential: 29 tasks x 5 seeds) | about 2.3 GPU-h |
| base | 58 | about 25 CPU-h |
| s0_12 | 58 | about 1 CPU-h |
| s0_3 | 30 | about 1.4 CPU-h |
| s0_4 | 58 | about 25 CPU-h |
| s0_10 | 32 | about 43 CPU-h |
| s0_2 | 30 | about 9 CPU-h |
| s0_6 | 1 (sequential: 29 tasks x 2 seeds) | about 5 GPU-h (likely more; time first) |

Core fit times are the recorded r760 `nnknn_ac` fit seconds of `allcase_fix_20261206_r760`; forest, ModernNCA and
TabPFN times are scaled from earlier sizing, not measured. Plan rule "timing before queueing": run one `base` job on
tabarena_363681 first and rescale.

## 7. To verify on r760 before queueing

- The run root holds `native_baselines_20261208/<task>/modernnca_q/evaluation/<one candidate>/s50..52` (S0-2 reads the
  winner's parameters there; `--source-runs` names another run root).
- The TabPFN checkpoints and package version on r760 (`python tools/t1_tabpfn_weights.py --check-only`) and the GPU
  (shared H100: `hold_vram` if needed); the raw-column path loads every TabArena frame (`native_baselines.raw_view`
  checks the rows against make_splits).
- A CUDA out-of-memory error on the shared H100 stops that (task, seed) of the sequential TabPFN job; there is no CPU
  fallback. Seeds that finished are read back on a rerun, so rerunning the same line after the GPU frees up completes
  the rest.
- Whether earlier development-seed `nnknn_ac` weights exist anyway (plan, section 4.1 first step). The probes do not
  depend on them: `base` trains its own.

## 8. Known limits

- Two development seeds: per-task conclusions are weak (seed SD is about the size of the per-task gaps, plan 2.4);
  the rules are on GMR over tasks.
- The cross-seed rule transfers a configuration between seeds; per-seed fitted objects (forests) are refitted per seed.
- `pairrf_diff` and the local linear correction work in the core's standardised representation (raw inputs for 19
  tasks, the core's MLP features for 10).
- S0-6 fits one TabPFN per query: exact but slow; the 500-row cap bounds it.

## 9. Stage 1 arms S1-1, S1-4, S1-7 (declared 2026-12-13, before any Stage 1 unit was run)

Status: exploratory development, our choice, not a PI decision; no Stage 1 result is known. Plan section 4.2 (S1-1,
S1-4, S1-7 as they stand after the reviewer corrections). Not implemented yet: S1-2 `nnknn_be`, S1-3 `nnknn_val`, S1-5
(`pairrf_diff` as a reuse option of the new cores), S1-6 (conditional on S0-6).

Code: `model/t1/nnknn_wide.py` (family `nnknn_wide`), `model/t1/allcase_hyg.py` (families `nnknn_ac_hyg`,
`nnknn_acd`), `tools/t1_sota_stage1.py` (arms, configurations, units, jobs, timing, summary), driven through
`tools/t1_sota_gap.py` (`configs --arm`, `run --arm`, `jobs --arm [--timing]`, `timing`, `summarize --stage 1`); the
families are registered in `tools/t1_grid_search.py` (`fit_candidate`, `prediction`, `fit_trial`'s numeric-column
extra and case count; the existing families' sets and code paths are unchanged, tested). Configuration lists:
`configs/t1/sota_gap_20261213/stage1/<arm>.json` and `stage1/plan.json` (`configs --check` compares them with the
code). Tests: `tests/test_t1_sota_stage1_20261213.py`. Not edited: `model/nnknn_model.py`, `model/common/core.py`,
`model/t1/allcase_fix.py`, any Table 1 code path, any finished unit.

### 9.1 Protocol

- **Development seeds 20 and 21, validation rows only.** `run --arm` refuses every other seed; no evaluation seed is
  run and no test row enters a choice. As in Stage 0 (section 2), the pair-RF contexts (`build_context`) also retrieve
  the development seed's test split and keep its targets in the context state; nothing reads them for a choice or a
  score. Evaluation seeds 50-52 are run later only for arms declared here first.
- **Budget:** every arm and its parent train at 300 epochs, patience 40 (the evaluation budget is the selection budget,
  plan S1-4).
- **Early-stopping rows are separate from scoring rows:** every Stage 1 unit, parents included, early-stops and
  restores its best epoch on validation half A of its own seed (`val_halves`, section 2); its prediction covers all
  validation rows and is scored on the rows all / A / B. The unit config records `early_stop_rows = "A"`. Reason: the
  arms `ac_hyg`, `wide` and `wide_fact` may stop on the validation error, so stopping and scoring on the same rows
  would favour them over `ac` (which stops on the loss) in S1-1 and S1-4, the H10 test itself.
- **Selection and scoring rows are separate (cross-seed rule, section 2):** per task, the configuration (and for the
  pair-RF arms the configuration x adapter option) is chosen on one development seed's validation half B (error, then
  loss, then the declared order) and scored on the other seed's validation half B, both ways. Half A of either seed
  enters no choice and no score.
- **Diverged configurations:** a fit with a non-finite training loss (`nnknn_wide`) or a non-finite validation
  prediction (any family) is recorded as a complete unit with error and loss inf on every row set (and a non-finite
  score of a finished fit becomes inf): it is the worst option on both seeds, never a finalist, and it cannot leave a
  task incomplete.
- **Equal counts:** every comparison of an arm with its parent selects from 32 configurations on each side (the size
  of the all-case grid). The parent `ac` is the all-case grid (representation {raw, mlp} x `lr_case` {0.001, 0.01} x
  S {1, 4} x \( \tau \) {0.25, 0.5, 1, 2}, `top_k` 10, `pre_topk_mask` false) re-run on the development seeds at 300 / 40
  as new units of this study: the recorded grid screened at 150 / 30 and refitted at 600 / 60, and kept no weights for
  its screen units, so its recorded choice cannot be the parent (plan section 4.0).
- **Pair RF (arms `ac_rf`, `wide_rf`):** on each seed the 3 best screen configurations by half-B validation error
  (then loss, then order; a diverged configuration is never a finalist) are that seed's finalists; their union is given
  the pair random forest on both seeds (Heuzi's local pair forest, K = 10, leaf 5 / 20, modes res / ren: the 4 options
  of the current pair RF; S0-9 decides later whether "no adapter" joins). The options for scoring seed s are the
  finalists of the other seed x adapter option, chosen on the other seed's half B and scored on seed s's half B, so no
  scoring seed's own rows filter its option set. A finalist whose adapter context is unavailable on either seed (for
  example a class absent from the retrieved cases) is dropped on both seeds alike. The parent `ac_rf` uses the same
  rule on the ac finalists.
- **Tasks:** focus 12 + guard 4 first (section 3), plus `regression__tabarena_363705` for `ac` and `acd` (S1-7: the
  task with 1,206 conflicting duplicate test rows that motivates H11). S1-7 and its watch table are read on focus +
  guard + tabarena_363705; every other rule on focus + guard. The same commands take `--tasks` for the extension to 29
  tasks, which is development data as well.
- **Timing before queueing:** `jobs --arm ARM --timing` (or `timing --arm ARM --device cpu|cuda`) trains 3
  configurations of the arm on tabarena_363681 seed 20 for 5 epochs (no early stop) and records seconds per epoch and
  peak memory (GPU: torch peak allocated; CPU: the process's peak resident set, an upper bound including the data).
  These are recorded units (`s1timing/...`) and enter no rule.

### 9.2 Arms, families and search spaces

| arm | family | configurations | device | plan item |
|---|---|---|---|---|
| `ac` | `nnknn_ac` (allcase_fix, unchanged) | the all-case grid, 32 | CPU | parent of S1-1, S1-4, S1-7 |
| `acd` | `nnknn_acd` | the all-case grid, 32 (the same list) | CPU | S1-7 (H11 b) |
| `ac_hyg` | `nnknn_ac_hyg` | 100 random (seed 2026121341); the first 32 are the equal-count set | CPU | S1-4 (H5, H7, H10) |
| `wide` | `nnknn_wide` | 32 random (seed 2026121311) | GPU | S1-1 (H1) |
| `wide_fact` | `nnknn_wide` | 8 cells x 8 paired configurations (seed 2026121312) | GPU | S1-1 factorial (H1) |
| `ac_rf` | pair RF on `ac` finalists | finalists x 4 options | CPU | parent of S1-1 |
| `wide_rf` | pair RF on `wide` finalists | finalists x 4 options | CPU | S1-1 |

**`nnknn_wide`** (model docstring): encoder = optional PLR-lite embeddings of the leading numeric columns (ModernNCA's
`PLREmbeddings`, lite) -> `Linear(., dim)` -> `n_blocks` x (BatchNorm, Linear(dim, dim), ReLU, Dropout) -> BatchNorm;
distance \( d_i(q) = \lVert e(q) - e(c_i) \rVert_2 \) from one matrix product (no [B, N, D] tensor); score
\( z_i = b_i - d_i \); attention \( w = \mathrm{softmax}(z / \tau) \) over the eligible cases; output
\( \sum_i w_i y_i \) (class mass or value: a convex combination of stored labels). The final BatchNorm's affine scale
is the learned global diagonal weight of the embedding that the plan names. Training: leave-one-out by case id (the
query's own case is never eligible), candidates per batch = all cases or a uniform sample of `sample_rate`, AdamW
(encoder: `lr`, `weight_decay`; biases: `lr_bias`, no decay; log temperature: `lr`, no decay), classification loss
\( -\log \sum_{i \text{ eligible}, y_i = y} w_i \) in log space, regression MSE; early stopping on the validation loss
or error (`stop_metric`). The whole training set sits on the device. Main space (`wide`): PLR on, `n_frequencies`
integer uniform [16, 96], `frequency_scale` log-uniform [0.01, 10], `d_embedding` integer uniform [16, 32], `dim`
{128, 256, 512}, `n_blocks` {0, 1, 2}, `dropout` uniform [0, 0.5], `lr` log-uniform [1e-4, 1e-2], `weight_decay`
log-uniform [1e-6, 1e-3], \( \tau \) log-uniform [0.1, 4], `learn_tau` {off, on}, `case_bias` {off, on} (searched, not
fixed; plan section 6 item 6), `lr_bias` log-uniform [1e-3, 1e-1] when the bias is on, `sample_rate` 1.0 (all cases)
with probability 0.25 else uniform [0.05, 0.6], `batch_size` {128, 256, 512}, `stop_metric` {loss, error}.

The plan asks for 48 random configurations; S1-1 draws 32 so that `wide` selects from as many configurations as the
32-configuration `ac` grid (equal-count rule). The plan's "weighted Euclidean distance with global diagonal weights"
is the plain Euclidean distance after the final BatchNorm, whose affine scale is that diagonal weight in eval mode.
AdamW's weight decay also acts on the encoder's BatchNorm and Linear biases (as in ModernNCA).

**Factorial (`wide_fact`, the H1 test):** PLR {off, on} x width (`dim`) {32, 256} x (AdamW weight decay + dropout)
{off: both 0, on: the drawn values}. Configuration index j (8 per cell) draws every other value once from the main
space (with `n_blocks` {1, 2}, so dropout acts) and is shared by the 8 cells (paired cells). Each factor level is the
union of its 4 cells: 32 configurations per level, equal counts.

**`nnknn_ac_hyg`** (S1-4, training-loop hygiene only, the ac model unchanged): `stop_metric` {loss, error},
`case_bias` {on, off} (off: the biases stay at the warm-start constant, which the softmax ignores), `learn_tau` {off,
on} (a log-scale parameter at `lr_case`, no decay; `base.tau` follows it), `clip` {total 0.5 (ac), each optimizer
group 1.0, none}, and the wider ranges \( \tau \) log-uniform [0.0625, 8], `lr_case` log-uniform [1e-3, 1e-1], S {1, 2,
4, 8}, representation {raw, mlp}. With the ac settings the loop is `allcase_fix.train` step for step (tested). Not
included from the plan's S1-4 list: the learning-rate schedule, Adam \( \beta_2 = 0.95 \) and an L2 penalty on the
per-case parameters (left for a later declared arm). A "drop" verdict for S1-4 therefore does not refute H5 as the
plan words it (`summary.md` says so). The clip set adds `total 0.5` (the ac setting) to the plan's options.

**`nnknn_acd`** (S1-7): `allcase_fix.build` and `allcase_fix.train` unchanged with the ac switches and `loo =
id_or_distance` (a case at learned distance below 1e-8 from a training query is also left out). This is the switch set
of `nnknn_aa_idd` (audit ablation), which was evaluated on seeds 50-52 with each task's fixed ac candidate; `nnknn_acd`
is the development-seed arm with the ac grid re-selected. No new code path.

### 9.3 Decision rules (development-seed scoring rows; thresholds from the plan, our choice)

| rule | comparison | keep / conclusion when |
|---|---|---|
| S1-1 (a) | `wide_rf` vs `ac_rf` (32 vs 32, finalists + pair RF) | GMR \( \le 0.95 \) |
| S1-1 (b) | `wide_rf` vs ModernNCA-q (the S0-2 refit, retrieval only) | GMR \( \le 1.00 \), else "another ModernNCA" |
| S1-1 factorial | factor on vs off (32 vs 32 configurations, each of PLR, width, AdamW + dropout) | GMR \( \le 0.97 \): the factor is a component of H1 |
| S1-4 | `ac_hyg` (first 32) vs `ac` (32) | GMR \( \le 0.98 \) |
| S1-4 budget | `ac_hyg` 100 vs `ac_hyg` 32 (same scoring rows) | GMR \( \le 0.97 \): budget matters, the final comparison uses 100 |
| S1-7 | `acd` vs `ac` (32 vs 32) | GMR \( \le 0.98 \); per-task errors of car, tabarena_363705, regression wine listed |

Reference rows (no rule): `wide` vs `ac` and `wide` vs ModernNCA-q (retrieval only), `ac_rf` vs `ac`, `wide_rf` vs
`wide`. W/T/L and GMR are those of section 5 (`tools/t1_pair_gate.compare` on the scoring-row errors). Caveat for
S1-1 (b): ModernNCA-q's configuration was chosen by its own grid on the validation rows of both development seeds, so
that comparison does not have separate selection and scoring rows on the ModernNCA side, and the S0-2 refit
early-stopped on all validation rows of its seed. ModernNCA-q is read on the same half-B scoring rows as `wide_rf`;
both of these favour ModernNCA, so they make rule (b) harder to pass, not easier.

### 9.4 Units

`runs/t1/sota_gap_20261213_r760/<task>/<family>/<stage>/<cid>/s<seed>` (stage `s1`, the factorial `s1f`): per-epoch
numbers as TensorBoard steps, `validation_prediction` / `validation_target`, records `row` and `scores` (rows all / A /
B), state `model` (weights and info; every unit keeps its weights). Pair RF: `runs/t1/<study>/s1rf_<arm>/<task>/
<cid>_{ctx,rf_l0,rf_l1,preds}/s<seed>` (the Stage 0 unit functions). Timing: `runs/t1/<study>/s1timing/
tabarena_363681/<arm>/<cid>_<device>_e<epochs>/s20`. `summarize --stage 1` reads these only and writes
`results/t1/<study>/stage1/` (`choices.csv`, `comparisons.csv`, `scoring_errors.csv`, `timing.csv`, `missing.csv`,
`summary.md`; exit 2 while a unit is missing). A unit is not checkpointed inside its fit: a killed fit restarts.

### 9.5 Jobs and estimated cost (estimates, not measured; focus 12 + guard 4, plus tabarena_363705 for `ac` / `acd`, 2 seeds)

| arm | job lines | estimate |
|---|---|---|
| `ac` | 52 (task x seed x chunk of at most about 4 h; 12 of them tabarena_363705) | about 128 CPU-h (89 + 39 for tabarena_363705) |
| `acd` | 52 | about 128 CPU-h |
| `ac_hyg` | 122 | about 420 CPU-h (likely low: lr up to 0.1 and S up to 8 may run to the 300-epoch cap) |
| `wide` | 1 sequential `--device cuda` line | about 12 GPU-h (a guess; replace by the timing run) |
| `wide_fact` | 1 sequential `--device cuda` line | about 24 GPU-h (a guess) |
| `ac_rf` | 192 (task x seed x finalist index 0..5; an index past the finalists does nothing) | at most about 92 CPU-h |
| `wide_rf` | 192 | at most about 300 CPU-h (pair forests on 128-512-d embeddings are costly) |

CPU estimates scale the recorded r760 `nnknn_ac` fit seconds of each task (`allcase_fix_20261206_r760`) by 1.3 (1.5 more
for hygiene configurations); the GPU numbers assume about 120 epochs of 0.01 s steps. Order: timing lines first; then
`ac`, `acd`, `ac_hyg` (CPU queue) and `wide`, `wide_fact` (GPU, one process at a time on the shared H100); `ac_rf` /
`wide_rf` after their screens (`jobs` prints a warning for them: a line queued before its screen is complete stops
with "screen units missing"); `summarize --stage 1` last. Job files are separate per arm (no dependencies in the
queue). GPU job names carry a short hash of their task list, so two task lists of the same size do not collide in the
append-only r760 queue. CPU lines use `--threads 1`; the r760 budget of 32 is their only throttle, so the CPU timing
line of `wide` should not run alongside many other lines.
