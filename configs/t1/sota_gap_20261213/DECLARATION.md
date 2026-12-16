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
Stage 1 round 2 (corrected wide core, parity check, fair ModernNCA reference, ensemble) is declared in section 10.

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

## 10. Stage 1 round 2: corrected wide core, parity check, fair ModernNCA reference, shared-weight ensemble (declared 2026-12-13, before any round-2 unit was run)

Status: exploratory development, our choice, not a PI decision. Declared after the round-1 `wide` screen had been read
(retrieval only, `wide` vs ModernNCA-q 0/0/15, GMR 1.1975) and before any unit of the arms below was run. Code:
`model/t1/nnknn_wide2.py` (families `nnknn_wide2` and `nnknn_be`), `tools/t1_sota_stage1.py` (arms, summary),
`tools/t1_sota_gap.py` (entry point), tests `tests/test_t1_sota_stage1_r2_20261213.py`; configuration lists
`stage1/{wide2,wide2_par,mnca_s1,be}.json` and `stage1/plan_r2.json`. Unchanged: `model/t1/nnknn_wide.py`, the round-1
arms, their files and `stage1/plan.json` (byte-identical, tested), every recorded unit, `model/nnknn_model.py`,
`model/common/core.py`, Table 1 code.

### 10.1 What the round-1 diagnosis found (read in the code; no hard bug in `nnknn_wide`)

`nnknn_wide` does not contain ModernNCA-q as a special case, and the round-1 comparison was not equal:

1. Protocol (favours ModernNCA-q). `mnca_q` is the S0-2 refit of the native_baselines_20261208 winner, whose
   configuration was chosen on all validation rows of both development seeds and which early-stopped on rows A + B;
   `wide` early-stopped on half A and was chosen on the other seed's half B. The gap was largest on the tasks with the
   fewest scoring rows (yacht, tabarena_363625, 363626, 363614).
2. Inputs: ModernNCA-q quantile-transforms the numeric columns (to a normal, fitted on the training rows with noise);
   `wide` used the standardised inputs, on which PLR frequencies with \( \sigma > 1 \) (about a third of the draws) give
   near-random codes.
3. Encoder: ModernNCA's block is BN, Linear(dim, d_block), ReLU, Dropout, Linear(d_block, dim); `wide`'s is BN,
   Linear(dim, dim), ReLU, Dropout. ModernNCA has a final BN only when `n_blocks` > 0; `wide` always.
4. Training step: ModernNCA uses \( \max(2, \lceil N/1024 \rceil) \) batches per epoch and the batch itself plus
   \( \lfloor r (N - B) \rfloor \) other rows as candidates (at least about 65% of the cases); `wide` used a uniform
   share \( r \in [0.05, 0.6] \) of the cases in 75% of its draws, batches of 128-512 rows, one joint BN pass over
   queries and candidates (ModernNCA: two passes).
5. Search space misplaced: 27 of the 32 chosen `wide` configurations had \( \tau \ge 1 \) (three near the upper edge 4),
   while the draw put about 62% of its mass below 1; about 10 of 32 draws had `lr` < 3e-4 with 1-4 steps per epoch;
   `d_embedding` was capped at 32 (ModernNCA: 34).
6. Per-case biases under AdamW moved every case each step through Adam momentum, also cases that were not sampled.
7. `stop_metric` "error" duplicates "loss" for regression and is coarse on small half-A sets for classification.
8. Classification loss: ModernNCA `nll(log(mixture + 1e-7))` (every query counts) vs the exact \( -\log \sum \) over
   eligible same-class cases (a query without one is skipped).

### 10.2 What changed: family `nnknn_wide2` (every difference a switch, ModernNCA-q's choice by default)

| switch | values (first = ModernNCA-q's choice) | resolves |
|---|---|---|
| `input` | `quantile` (modernnca_q's `QuantileNumeric`, same fit and seed, tables stored in the state) / `standard` | 2 |
| `block`, `d_block` | `mnca` (vendored `MLP_Block`) / `plain` (`nnknn_wide`'s block) | 3 |
| `final_norm` | `mnca` (BN only with blocks) / `always` | 3 |
| `sampling` | `mnca` (ModernNCA's batches and candidates; `batch_size` null) / `uniform` (`nnknn_wide`'s, `batch_size`) | 4 |
| `encode` | `separate` (two train-mode BN passes) / `joint` | 4 |
| `cls_loss` | `mnca` / `exact` | 8 |
| `case_bias`, `lr_bias` | off / on with a lazy Adam step that updates only the step's candidate cases, no decay | 6 |
| `learn_tau` | off / on | - |
| `stop_metric` | `loss` / `error` | 7 |

The prediction is unchanged in kind: \( \hat y(q) = \sum_i w_i y_i \) with \( w = \mathrm{softmax}((b - d)/\tau) \) over
the stored training cases (own case excluded in training and for training queries), \( d \) the Euclidean distance of
the encoder outputs. One AdamW group over the encoder (ModernNCA's). With `parity_params` (the switches above at their
first value, no bias, \( \tau \) = ModernNCA's T) and copied weights the model gives ModernNCA-q's prediction and its
training-step loss, encoder gradient and BatchNorm running statistics on a small fixture (tested, tolerance 1e-4). The
whole training trajectory is not compared: the two codes draw batches and candidates from different random streams,
which is expected and not a difference of the method. The retrieval interface (`retrieve`, `cases`, `labels`,
`case_ids`, `biases`, `tau`) is the one `allcase_pair_adapter.build_context` and the deletion tools read (tested).

Corrected space (`wide2`, 32 random configurations, generator seed 2026121321): `input` quantile, PLR on with
`n_frequencies` integer uniform [48, 96], `frequency_scale` log-uniform [0.01, 0.2], `d_embedding` integer uniform
[16, 64]; `dim` {128, 256, 512}, `n_blocks` {0, 1, 2}, `block` mnca with `d_block` {256, 512, 1024}, `final_norm` mnca;
`dropout` uniform [0, 0.4]; `lr` log-uniform [3e-4, 1e-2], `weight_decay` log-uniform [1e-5, 1e-3]; \( \tau \) = 1 with
probability 1/2, else log-uniform [0.5, 8] (round-1 winners sat at 1-4); `learn_tau` off; `case_bias` on with
probability 1/4 (`lr_bias` log-uniform [1e-4, 1e-2]); `sampling` mnca with `sample_rate` uniform [0.2, 0.8]; `encode`
separate; `cls_loss` mnca; `stop_metric` loss.

### 10.3 Arms

| arm | family / stage | configurations | device |
|---|---|---|---|
| `wide2` | `nnknn_wide2` / `s1` | the 32 of 10.2 | cuda, one sequential line |
| `wide2_par` | `nnknn_wide2` / `s1p` | `parity_params` of each of the 32 ModernNCA-q grid points (declared); per task only the point of the recorded native_baselines_20261208 `modernnca_q` winner is run (its trial parameters only, `t1_sota_gap.mnca_winner`; one option) | cuda, one sequential line |
| `mnca_s1` | `modernnca_q` / `s1` | the 32 points of `grids.modernnca_q` (configs/t1/native_baselines_20261208, the same in its 4 yamls) in declared order | cpu, chunked lines |
| `be` | `nnknn_be` / `s1` | `wide2` configuration j with `members` 8 (j even) or 16 (j odd): paired with `wide2` | cuda, one sequential line |
| `wide2_rf`, `be_rf` | pair RF on the finalists (as `wide_rf`) | 3 finalists per seed x 4 adapter options | cpu |

`mnca_s1` and `wide2_par` skip classification tabarena_363702 (no numeric column: modernnca_q equals modernnca); the
other arms run focus 12 + guard 4. Every arm uses the Stage 1 protocol of 9.1: development seeds 20 and 21, 300 / 40,
early stopping and best-state restore on half A, cross-seed choice on half B, scored on half B.

`nnknn_be` (TabM-mini style shared-weight ensemble): the encoder input after the PLR embeddings is multiplied by a
per-member trainable adapter (initialised with random signs, one per source column); every other layer is shared and
BatchNorm sees the members' rows as one batch. Member j forms its own attention \( w_j \) over the stored cases and its
own prediction \( w_j^\top Y \); training minimises the mean of the member losses on the same batch and candidates; the
prediction is the mean of the member predictions, \( \bar w^\top Y \) with \( \bar w = \frac{1}{k} \sum_j w_j \): still a
convex combination of stored-case labels, with the mean attention as the retrieval output (`weights`; `scores` =
\( \tau \log \bar w \), so that \( \mathrm{softmax}(\text{scores} / \tau) = \bar w \)). The pair forest reads the member-mean
embeddings; the deletion tools renormalise \( \bar w \) over the remaining cases (for k > 1 an approximation of
renormalising each member, declared). The sign rows of the members are distinct whenever the
\( 2^{c} \) sign patterns of the \( c \) source columns allow it (\( 2^{c} \ge k \); drawn without replacement), so no
two members start identical on the few-column tasks (airfoil 5, yacht 6, car 7 columns); with \( 2^{c} < k \) repeats
are unavoidable. The adapters sit in the encoder's AdamW group and get its weight decay (our choice: one optimiser group
as in ModernNCA; the decay pulls the adapters slowly towards zero and is small at the declared `weight_decay` of at
most 1e-3).

### 10.4 Decision rules (development-seed scoring rows; thresholds our choice)

| rule | comparison | conclusion |
|---|---|---|
| parity | `wide2_par` vs `mnca_s1_w` (mnca_s1's unit of the winner's grid point, no choice: the same configuration under the same protocol) | \( 0.97 \le \) GMR \( \le 1.03 \): the implementation is at parity; otherwise a difference remains |
| ensemble | `be` vs `wide2` (paired configurations) | GMR \( \le 0.98 \): keep |
| (a) twins | `wide2_rf` / `be_rf` vs `ac_rf` | GMR \( \le 0.95 \): keep |
| (b) twins | `wide_rf`, `wide2_rf`, `be_rf` vs `mnca_s1` | GMR \( \le 1.00 \), else another ModernNCA |

Every round-1 "vs `mnca_q`" row keeps its place, labelled "leaky reference", and gets a twin row against `mnca_s1`.
`wide2_par` vs `mnca_s1` is not a parity test: `wide2_par` runs the recorded native_baselines_20261208 winner, which was
chosen on all validation rows of both development seeds (half B included), while `mnca_s1` makes the cross-seed choice
among 32 points. Its GMR therefore contains the selection leak (`mnca_s1_w` vs `mnca_s1`) even when the two
implementations are at parity, and it is a reference row.

The parity band is read against ModernNCA's own run-to-run noise. The parity row leaves only noise differences: the
order in which the parameters are built (PLR, Linear, blocks in `nnknn_wide2`; blocks, Linear, PLR in ModernNCA), so
the same seed gives different initial weights; an explicit generator for batches and subsamples against the global
RNG; cuda against cpu; the expanded-form distance against `cdist`. Before reading a GMR inside the band as tight, compare
it with the per-task spread of `mnca_s1` across the two seeds.

Verdicts are printed on whichever tasks are complete on both sides; a partly finished round can print a verdict on
fewer than the declared tasks. Read the `tasks` column before acting on any verdict.

Reference rows (no rule): `wide2_par` vs `mnca_s1` (recorded winner vs cross-seed choice, includes the selection
leak), `wide2` vs `wide`, `wide2` / `be` vs `mnca_s1`; the leak split `mnca_q` vs `mnca_s1_w`
(early stopping on A + B vs A, same configuration), `mnca_s1_w` vs `mnca_s1` (choice on the scoring rows vs the
cross-seed choice), `mnca_q` vs `mnca_s1` (both); `wide2_rf` / `be_rf` vs their screens; `wide2_rf`, `be_rf`, `be`,
`wide2` vs `tabpfn8_B` (the S0-7 TabPFN v2 prediction on the same half-B rows, no selection); and the diagnosis-5a
rows `<arm>_oracle` vs `mnca_q` for `wide`, `wide2`, `be`, `mnca_s1` (the best of 32 on the arm's own half B: as leaky
as `mnca_q`; if the oracle of `wide` stays above `mnca_q`, the round-1 gap is the model and its inputs, not the
protocol). `screen_spread.csv` lists per arm, task and seed the diverged count, min / median / max half-B error of
the 32 configurations, the cross-seed pick and its rank, and the oracle. The optional `mnca_fix` arm of the analysis
is not added: `mnca_s1_w` gives the same two leak measurements from units that `mnca_s1` runs anyway.

### 10.5 Units, jobs and estimated cost (estimates, not measured)

Units as 9.4: `runs/t1/<study>/<task>/nnknn_wide2/s1/<cid>/s<seed>` (`wide2`), `.../nnknn_wide2/s1p/...`
(`wide2_par`), `.../modernnca_q/s1/...` (`mnca_s1`; state `model` = the quantile transform and the network together,
`records.pack`, as S0-2), `.../nnknn_be/s1/...` (`be`); pair RF under `s1rf_wide2` / `s1rf_be`. `wide2_par` needs the
native_baselines_20261208 evaluation units under the run root (or `--source-runs`), read for the winner's parameters
only.

| arm | job lines | estimate (a guess until the timing lines have run) |
|---|---|---|
| `wide2` | 1 sequential `--device cuda` line | about 10 GPU-h (150 epochs x (0.05 s + 0.02 s per step), 2-4 steps per epoch) |
| `be` | 1 sequential `--device cuda` line | about 19 GPU-h (the per-epoch cost of `wide2` x 3) |
| `wide2_par` | 1 sequential `--device cuda` line | about 0.3 GPU-h (one configuration per task and seed) |
| `mnca_s1` | 30 (task x seed; all 32 configurations fit in one chunk of at most about 4 h) | about 24 CPU-h (S0-2's per-epoch cost x 110 epochs x 1.2 per unit) |
| `wide2_rf`, `be_rf` | 192 each | at most about 300 CPU-h each (as `wide_rf`; 256-d features assumed) |

Order: `timing --arm wide2|be --device cuda` and `timing --arm mnca_s1` first; then `wide2_par` and `mnca_s1` (the
parity check); then `wide2` and `be` (GPU, one process at a time); then `wide2_rf` / `be_rf` after their screens;
`summarize --stage 1` last.

Before queueing on r760:

- `wide2_par`: its job line passes no `--source-runs`, so `$NNKNN_RUNS` on r760 must hold
  `native_baselines_20261208/<task>/modernnca_q/evaluation/<one candidate>/`. Check one real winner first:
  `python -c "from tools import t1_sota_stage1 as s1; print(s1.winner_index('regression__airfoil'))"` must print a grid
  index, not None and not an AssertionError (more than one candidate directory, or recorded parameters that are not a
  grid point).
- GPU memory is not estimated in the job lines (`mem_gb` there is host RAM). A hand estimate for the worst task,
  classification tabarena_363681 (N 3000, D 120), with k = 16, `d_embedding` 64, `d_block` 1024, 2 blocks and
  `sample_rate` 0.8, is a peak of about 5-8 GB. The `timing --arm be --device cuda` line runs on that task and records
  `peak_gpu_gb`; read it before the `be` line is queued.

## 11. Top-k ensembles of the screen (summary only; declared 2026-12-13, before any top-k number was computed)

Status: exploratory development, our choice, not a PI decision; development seeds 20, 21 only. Declared after the
round-1 diagnosis 5a had been read: the best of the 32 `wide` configurations on a seed's own half B matches ModernNCA-q
(GMR 0.997 over 15 tasks), the configuration chosen on the other seed's half B loses (GMR 1.1975), the pick ranks
typically 5-15 of 32 on the scoring seed, and the pick differs between the seeds on 13 of 16 tasks. Single-configuration
selection on the small validation halves is therefore the weak step. No unit is trained: `summarize --stage 1` reads the
`validation_prediction` and `validation_target` arrays every screen unit already records (all validation rows; class
probabilities for classification, values for regression; the families `nnknn_wide`, `nnknn_wide2`, `nnknn_be` and
`modernnca_q` all record them).

Arms `<arm>_top3`, `<arm>_top5`, `<arm>_top8` for every screen arm with 32 configurations, `wide`, `wide2`, `be` and
`mnca_s1` (the baseline gets the same treatment). For scoring seed \( s \), the 32 configurations are ranked on the
other development seed's half B (error, then loss, then declared order; a diverged configuration is never ranked), the
best \( k \) are kept, and the mean of their predictions is scored on seed \( s \)'s half B: regression the mean value,
classification the mean class probability (for `wide2` / `be` the mean label-weighted attention), then argmax. A kept
configuration without a finite prediction on seed \( s \) (diverged there) makes the error of the cell inf, the same
charge the pick-1 choice gets; no member is dropped or replaced, so no scoring-seed information enters the ensemble. The
ensembles are equal-weight; no weight and no \( k \) is fitted on the scoring rows.

Rows (`comparisons.csv`): `<arm>_top<k>` vs `<arm>` (the pick-1 cross-seed choice) for the four arms and the three \( k
\); `wide2_top<k>` and `be_top<k>` vs `mnca_s1_top<k>` (same treatment), vs `mnca_s1` and vs `tabpfn8_B`. Every row is a
reference row except one pre-stated rule on `<arm>_top5` vs `<arm>`: \( k = 5 \) is used for any later use of the arm
unless that GMR is above 0.98, in which case ensembling is dropped for the arm. `k` = 3 and 8 are read only to see
whether the answer depends on \( k \); they do not move the fixed \( k \). The rule gives one verdict per arm (four
verdicts: `wide`, `wide2`, `be`, `mnca_s1`), and \( k \) is fixed or dropped for each arm on its own row.
`screen_spread.csv` and all earlier rows are unchanged; `choices.csv` gets the top-k rows (option `top<k>:` followed by
the member configurations; `n_options` is the size of the pool, 32, and the members are the `+`-joined ids, at most \( k
\)).

## 12. Selection rules that never read the scoring rows (summary only; declared 2026-12-13, before any section 12 number was computed)

Status: exploratory development, our choice, not a PI decision; development seeds 20, 21 only. Declared after the
section 11 numbers had been read: the best of 32 on a seed's own half B beats the reference (GMR 0.92), the cross-seed
pick loses (GMR 1.143), the pick ranks about 10 of 32 on the scoring seed (median), and top-5 averaging recovers 4.5%.
Selection is the weak step. No unit is trained; `summarize --stage 1` computes the arms below from the stored
`validation_prediction` / `validation_target` arrays and the recorded half-A / half-B scores, for `wide`, `wide2`, `be`
and `mnca_s1` (the baseline gets identical treatment). For scoring seed \( s \) with other seed \( s' \):

- `<arm>_selA`: rank by seed \( s \)'s own half-A error (then loss, then declared order); pick-1.
- `<arm>_selAB`: rank by the mean of the two ranks (own half A, seed \( s' \) half B), ties by seed \( s' \) half-B
  error, then declared order; pick-1.
- `<arm>_selAB_top5`: the mean prediction of the best five under the selAB ranking (averaged as in section 11).
- `<arm>_greedy`: Caruana-style greedy ensemble selection with replacement on seed \( s \)'s own half A: start from the
  best single configuration there (selA order), add the configuration that most lowers the half-A error of the averaged
  prediction (ties by declared order), at most 10 picks, stop when no pick lowers it; a member counts once per pick.
  The starting configuration is ranked as selA (error, then loss, then declared order); later picks compare the
  half-A error only. On classification the error is the 0/1 error, so greedy often stops after one or two picks and
  is expected to sit close to selA there.

Every arm is scored on seed \( s \)'s half B, and none of the rules reads those rows to choose. selA and greedy reuse
half A, the half each unit early-stopped on; this is a mild optimistic reuse, applied equally to all four arms. A
configuration is ranked only with a finite error on every row set the rule ranks on; a kept member without a finite
stored prediction on seed \( s \) makes the cell inf (section 11 rule; no member is dropped or replaced). For greedy, a
pool member (finite half-A error) without a finite stored prediction makes the cell inf, even a member that greedy
would never pick; this makes greedy stricter than selA, selAB and selAB_top5 (charged only for a kept member), and it
is the same for all four arms. A stored prediction counts as non-finite when any of its validation rows is, including
seed \( s \)'s half-B rows; this changes only the score (the cell becomes inf), never which members are chosen.

Rows (`comparisons.csv`, all reference rows): each new arm vs `<arm>` (the cross-seed pick) and vs `<arm>_top5`; for
`wide2` and `be`, each new arm vs the same-named `mnca_s1` arm, vs `mnca_q` (leaky reference) and vs `tabpfn8_B`; and
`wide_top5`, `wide2_top5`, `be_top5` vs `mnca_q` (leaky reference). One pre-stated rule, one row (`wide2_<rule>` vs
`wide2`, verdict = the chosen rule): the selection rule for later rounds is the one among {cross-seed pick, top5, selA,
selAB, selAB_top5, greedy} with the lowest GMR vs the cross-seed pick on `wide2`, provided that GMR is <= 0.97 and the
same rule's `mnca_s1_<rule>` vs `mnca_s1` GMR is <= 1.00; otherwise top5 stays (with its section 11 rule). Read
literally: first take the single candidate with the lowest GMR (ties by the order listed), then check both conditions
on it; if it fails either, top5 stays and no other candidate is tried. The cross-seed pick has GMR 1 against itself,
so it never qualifies; if it is the lowest, top5 stays. As in section 11, `tools/t1_pair_gate.compare` leaves a task
whose cell is inf out of the GMR (the task counts only as a W/T/L loss), so a rule that diverges on some tasks has its
GMR taken over fewer tasks; the rule row's note gives the number of tasks with a finite log ratio for the candidate
and for its `mnca_s1` guard. Existing rows
and files are unchanged; `choices.csv` gets the new rows (option `<rule>:` and the `+`-joined members, `selected_on`
naming the seeds and halves read).

## 13. Round 3: TabPFN v2 on the be core's retrieved cases (declared 2026-12-13, before any be_pfn number was computed)

Status: exploratory development, our choice, not a PI decision; development seeds 20, 21 only; the 16 Stage 1 tasks
(focus 12 + guard 4). Declared after the round-2 numbers had been read: `be` beats `wide2` (GMR 0.8686, 16 tasks) but
stays behind the S0-7 TabPFN v2 line (`be` vs `tabpfn8_B` GMR 1.0506, W/T/L 6/2/8; `be_selAB_top5` 1.0198), and S0-6
found TabPFN v2 given only the `ac` core's retrieved cases level with full-context TabPFN (`pfnret` vs `pfn_full_sub`
GMR 0.9816, 29 tasks). Round 3 tests that route on the stronger `be` core.

`be_pfn` (GPU arm, `run --arm be_pfn`): for each task and scoring seed \( s \), the `be` configuration chosen
cross-seed (the pick-1 of arm `be`: chosen on seed \( s' \) half B among its 32 configurations) is loaded from its
recorded screen unit `runs/t1/<study>/<task>/nnknn_be/s1/<cid>/s<seed>`; nothing is retrained. For each scoring row
its top \( k \) training rows by the `be` core's attention, the mean over the ensemble members (the weights the `be`
prediction itself uses), are the context of TabPFN v2 exactly as in S0-6: 8 estimators, the raw columns of S0-7, one
fit per query on its own context, `random_state` = the split seed; a context with one class or a constant target
predicts that class or that constant. \( k \in \{32, 128, 512\} \) (a \( k \) above the number of training rows
uses all of them). Rows: \( R_s \) = seed \( s \)'s validation half B, at most 500 rows
(`sg.query_subsample` over the half-B rows, seeded by \( s \); all of half B when it has at most 500 rows). The cap
is the S0-6 per-split cap; S0-7 itself has none, so `tabpfn8_B` above scores all of half B. \( k \) for scoring seed
\( s \) is chosen on seed \( s' \)'s rows \( R_{s'} \) with the same `be` configuration (error, then loss, then the
order 32, 128, 512); seed \( s \) is never read to choose \( k \). On each seed the arm therefore runs the picks for
both scoring seeds (one unit per configuration and seed, at most two per seed), under
`runs/t1/<study>/s1pfn_be/<task>/<cid>_pfn/s<seed>`, which store the row indices, their targets and the per-row
prediction of every \( k \). A `be` pick recorded as diverged gives inf for every \( k \) (the pick-1 charge). The
arm stops at start when any `be` screen unit of its tasks is missing.

`be_pfn_mix` (summary only, no unit): the equal-weight mean of the `be` pick-1 prediction and the `be_pfn`
prediction (its chosen \( k \)) on \( R_s \): regression the mean value, classification the mean class probability,
then argmax. No weight is fitted.

Rows (`comparisons.csv`), every one on the same rows \( R_s \): `be_pfn` vs `tabpfn8_B@R`, vs `be@R`, vs `mnca_q@R`
(leaky reference), vs `mnca_s1@R`; `be_pfn_mix` vs `tabpfn8_B@R`, vs `be@R`, vs `be_pfn`, vs `mnca_s1@R`. `<arm>@R`
is the arm's recorded full-validation prediction read on \( R_s \): `be` and `mnca_s1` their cross-seed pick-1,
`mnca_q` the S0-2 prediction, `tabpfn8_B` the S0-7 TabPFN v2 fitted on all training rows. `be_pfn_rows.csv` lists
\( |R_s| \) against the half-B size per task and seed; the summary header says on how many the cap binds.

Pre-stated rules:

- (a) `be_pfn` vs `tabpfn8_B@R`: GMR <= 0.98, the hybrid route is kept; GMR >= 1.02, it is dropped; in between,
  undecided.
- (b) `be_pfn_mix` is kept over `be_pfn` only if `be_pfn_mix` vs `be_pfn` GMR <= 0.98.
- (c) `be_pfn` uses TabPFN v2 as its reuse stage: a result of rule (a) or (b) is a statement about the hybrid
  (NN-kNN retrieval followed by TabPFN v2), not about NN-kNN alone. Everything in this section is exploratory, on
  development seeds, and is not a win.

All other rows are reference rows. Units, files and cost: `stage1/be_pfn.json` holds the arm's declaration (no
earlier configuration file changes). One sequential `--device cuda` job line over the 16 tasks; `timing --arm be_pfn
--device cuda` first (the seed-20 pick of tabarena_363681 on 20 rows, all three \( k \), seconds per query and peak
GPU memory). Estimate, not measured: per task 2 seeds x at most 2 configurations x at most 500 rows x 3 \( k \) x
about 0.3 s per TabPFN fit, about the cost of the S0-6 job per task (twice the units of S0-6, 16 of its 29 tasks).

## 14. Round 4: be on the evaluation seeds (declared 2026-12-14, before any be_eval unit was run or any evaluation-seed number of be was computed)

Status: exploratory, our choice, not a PI decision. Declared after the round-2 and section 12 numbers had been read on
the development seeds (validation rows): `be` vs `mnca_s1` GMR 0.8743 (13/0/2), `be_selAB_top5` vs `tabpfn8_B` GMR
1.0198 (7/3/6). Section 12's pre-stated rule chose `selAB_top5`. This round asks whether that holds on the test rows of
the evaluation seeds, on all 29 tasks, against the recorded evaluation-seed baselines.

Arm `be_eval` (GPU arm, `run --arm be_eval`): all 29 T1 tasks, evaluation seeds 50, 51, 52, the same 32 `nnknn_be`
configurations as arm `be` (the same configuration ids, read from `stage1/be.json`). Each unit is trained exactly as a
`be` screen unit: 300 epochs, patience 40, early stopping and the best-state restore on validation half A of its own
seed. Units `runs/t1/<study>/<task>/nnknn_be/s2e/<cid>/s<seed>` hold what a `be` screen unit holds (history,
validation prediction and target, scores on the validation rows all / A / B, weights) and, for this arm only, the test
prediction, the test target and the test score. Nothing of an earlier arm changes. A diverged configuration is recorded
with inf scores (section 9.1). `stage2/be_eval.json` holds the declaration; `timing --arm be_eval` reads (or runs) the
`be` timing units.

Selection, fixed now (`summarize --stage 2`): for each task and evaluation seed \( s \), the 32 configurations are
ranked by the mean of their rank on seed \( s \)'s validation half A and their rank on seed \( s \)'s validation half
B (each by error, then loss, then declared order, among the configurations finite on both halves; ties of the mean by
the half-B error, then declared order). This is the evaluation-time form of section 12's selAB: there the second rank
came from the other development seed, here it comes from the seed's own half B, because each evaluation seed is
scored on its test rows. Half A is also the half every unit early-stopped on, so its rank reuses those rows. No test
row and no other seed is read to rank. `be_eval_top5` = the mean test prediction of the best 5 (regression the mean
value, classification the mean class probability, then argmax); `be_eval_pick1` = the best single configuration, a
reference. A kept member without a finite test prediction makes the cell inf (sections 11 and 12): left out of the GMR,
a loss in W/T/L; no member is dropped or replaced.

Comparisons (test rows of seeds 50-52, per-task mean over the 3 seeds; error: classification 1 - accuracy,
regression RMSE of the train-standardised target, as in the earlier final comparison; W/T/L and GMR by
`tools/t1_pair_gate.compare`): `be_eval_top5` and `be_eval_pick1` against every recorded evaluation-seed baseline the
summary can read: TabPFN v2 (S0-7, this study), CatBoost (native), TabM (native) and ModernNCA (quantile) of
native_baselines_20261208, the ac core retrieval only (allcase_fix_20261206_r760) and ac + pair RF (insert_clean_20261207_r760
arm full, the evaluation-seed counterpart of `rf4`), and F + pair RF (handoff_pairrf_r760); plus `be_eval_top5` vs
`be_eval_pick1`. Scopes: all tasks, classification, regression, and the 13 tasks never used by the `be` development
screen (the 29 minus the 16 of `FOCUS_GUARD`), labelled "tasks not used in development". Every baseline cell's split
digest and test size must equal the `be_eval` units' for the same task and seed (the summary stops otherwise); a
baseline that cannot be read is an absent row. The summary header states, per baseline, how its configuration was
selected in its own study and whether it is a single model or an ensemble.

This is exploratory with 3 seeds. The 16 development tasks informed the design of `be` and of its selection rule; the
baselines were tuned in earlier studies under their own protocols (their configurations chosen on the development
seeds, or not at all for TabPFN v2), while `be_eval` chooses among 32 configurations per evaluation seed on that
seed's validation rows and averages 5 of them. No claim of a win is made from this round. One rule row per baseline, for
orientation only: `be_eval_top5` vs the baseline GMR <= 0.98 "ahead", >= 1.02 "behind", else "level".

Cost (estimate, not measured): one sequential `--device cuda` job line, 29 tasks x 3 seeds x 32 configurations = 2,784
units. The `be` screen (16 tasks x 2 seeds x 32 = 1,024 units) took about 2 GPU-hours; scaling the Stage 1 per-task
formula (`config_seconds`) to that measurement gives about 5.3 GPU-hours.

## 15. Round 5: the native baselines under be_eval's treatment (declared 2026-12-14, before any round-5 unit was run or any round-5 number was computed)

Status: exploratory, our choice, not a PI decision. Round 4 compares `be_eval_top5` (32 configurations per evaluation
seed, early stopping on validation half A, ranked on that seed's halves A and B, the best 5 averaged) with recorded
baselines that chose one configuration on the development seeds and are single models. This round removes that
asymmetry for the three baselines that have a configuration grid: they get the same treatment as `be_eval`.

Arms (CPU arms, one thread each, as their native study; `run --arm <arm>`):

- `mnca_eval`: ModernNCA-q (`modernnca_q`, model/t1/native_baselines.py);
- `tabm_eval`: TabM with native inputs (`tabm_native`);
- `catboost_eval`: CatBoost with native inputs (`catboost_native`).

Grids: each arm runs its method's own 32-point grid of native_baselines_20261208 (`grids.<family>` of
`configs/t1/native_baselines_20261208/*.yaml`, the same in its 4 files) unchanged: the same points, in the same order
(`t1_grid_search.expand_grid`), with the same configuration ids (`config_id` of the parameters, the native study's
candidate names; for ModernNCA-q also the ids of Stage 1 arm `mnca_s1`). Files `stage2/<arm>.json`; no earlier file
changes.

Tasks and seeds: all 29 T1 tasks minus the tasks the native study declares a method cannot run (ModernNCA-q on
tabarena_363702: no numeric column), evaluation seeds 50, 51, 52. A task a method cannot run is an absent row in every
comparison of that arm.

Training: each (configuration, evaluation seed) is fitted as the native study fits a trial
(`native_baselines.fit` as called by `tools/t1_native_baselines.fit_trial`: its evaluation budget 300 epochs / patience
40, CatBoost's own iterations with early stopping after 40 rounds, one torch thread, the raw view without its test rows
for CatBoost and TabM, the numeric-column count for ModernNCA-q), with one change: its validation rows are validation
half A of the unit's own seed (early stopping and the best-state restore), as `be_eval` and Stage 1's `mnca_s1`. The
native study's optional `NNKNN_DETERMINISTIC` switch is not used. Units
`runs/t1/<study>/<task>/<family>/s2e/<cid>/s<seed>` record what a `be_eval` unit records (training numbers per epoch or
CatBoost iteration, validation prediction and target, scores on the validation rows all / A / B, test prediction, test
target and test score, the fitted model as the native study stores it). A fit that stops on its own non-finite check
(ModernNCA-q, TabM) is recorded with inf scores, so the ranking leaves it out, as the native study's ranking leaves out
a failed candidate.

Selection: `be_eval`'s rule of section 14, through the same code (`select_cells` / `eval_ranking`): for each task and
evaluation seed the 32 configurations are ranked by the mean of their rank on that seed's half A and on its half B; no
test row and no other seed is read. `<arm>_top5` = the mean test prediction of the best 5 (regression the mean value,
classification the mean class probability, then argmax); `<arm>_pick1` = the best single configuration.

Comparisons (`summarize --stage 2`, test rows of seeds 50-52, per-task means, GMR and W/T/L as in section 14; scopes
all, classification, regression and the 13 tasks not used in the be development screen), for each of the three arms:

- `be_eval_top5` vs `<arm>_top5`: the like-for-like row; orientation rule GMR <= 0.98 "ahead", >= 1.02 "behind",
  else "level";
- `be_eval_pick1` vs `<arm>_pick1` (reference);
- `<arm>_top5` vs the recorded native winner of the same method (`modernnca_q`, `tabm_native`, `catboost_native`;
  reference): what the treatment itself gives the baseline;
- `<arm>_top5` vs `tabpfn8` (reference).

Every round-5 unit's split digest and test size must equal the `be_eval` units' (the summary stops otherwise). An arm
with no unit gives absent rows; the round-4 rows stay as they are.

This remains exploratory: 3 seeds; 16 of the 29 tasks (focus 12 + guard 4) informed the design of `be` and of its
selection rule, the native grids were not designed here; TabPFN v2 has no configuration choice, so it is left as
recorded. No claim of a win is made from this round.

Cost (estimates, not measured; one thread per line on r760; `timing --arm <arm>` first, which prints the measured cost of
one unit on tabarena_363681 against the formula and the arm's total scaled by that ratio):

| arm | job lines (task x seed x chunk of at most about 3 h) | estimate |
|---|---|---|
| `mnca_eval` | 90 | about 77 CPU-h (`mnca_s1`'s unit estimate: S0-2's per-epoch cost x 110 epochs x 1.2 + 10 s; 28 tasks x 3 seeds x 32) |
| `tabm_eval` | 90 | about 54 CPU-h (`t1_native_baselines.job_estimate` per epoch x 110 epochs x 1.2 + 10 s; 29 x 3 x 32) |
| `catboost_eval` | 87 | about 5 CPU-h (`t1_native_baselines.job_estimate` per trial (job / 73 trials) x 1.2 + 5 s; 29 x 3 x 32) |

## 16. Round 6: a learned adaptation step inside the be core (declared 2026-12-14, before any bea unit was run or any bea number was computed)

Status: exploratory, our choice, not a PI decision; development seeds 20, 21 only; the 16 Stage 1 tasks (focus 12 +
guard 4). Declared after the round-4 numbers had been read on the evaluation seeds: `be_eval_top5` is level with
TabPFN v2 overall (GMR 0.9973) but behind on regression (GMR 1.0385, W/T/L 4/0/11), worst on small regression tasks
with smooth targets (yacht 1.44, body_fat 1.13, airfoil 1.11, energy_efficiency 1.08), and level with or behind TabM
on regression. A post-hoc pair random-forest adapter on `be` gave nothing (`be_rf` vs `be` GMR 1.0329).

H7: `be` predicts a weighted mean of stored labels, \( \hat y = \sum_i w_i y_i \). A weighted mean of labels cannot
move a prediction off the range of its neighbours' labels, which biases it on smooth targets and near class
boundaries. An adaptation term trained jointly with the retrieval, in the encoder's representation, can correct each
case's label towards the query.

### 16.1 Family `nnknn_bea`

`nnknn_bea` is `nnknn_be` (section 10.3) with one addition; the code reuses `nnknn_be`'s classes and training loop
(`model/t1/nnknn_wide2.py`, `AdaptiveCBR`): the same encoder, inputs, sampling, candidate sets and own-case masks,
attention, loss form, optimiser, early stopping and best-state restore. For query \( q \), ensemble member \( j \) and
case \( i \), let \( h_q, h_i \) be member \( j \)'s encoder outputs (after the member's sign adapters, the vectors
the `be` distance is computed on). The adaptation network
\( \delta_\theta(q, i) = W_2\,\mathrm{Dropout}(\mathrm{ReLU}(W_1 [h_q - h_i, h_q, h_i] + b_1)) + b_2 \) is a
one-hidden-layer MLP shared by all cases and all members (the members differ only through their \( h \)). Member
\( j \)'s prediction is \( \sum_i w_{ji} c_{ji} \) with

- regression: \( c_{ji} = y_i + \delta_\theta(q, i) \), in the train-standardised target scale;
- classification: \( c_{ji} = \mathrm{softmax}(a \cdot \mathrm{onehot}(y_i) + \delta_\theta(q, i)) \), with
  \( \delta_\theta \in \mathbb{R}^C \);

and the model's prediction is the mean over the members, as in `be`. The training loss is `be`'s on these member
mixtures: the mean over members of the MSE (regression) or of \( -\log(\text{mixture}_{y} + 10^{-7}) \)
(classification, `cls_loss` mnca; `bea` refuses `exact`). The adaptation network is part of the model, a learned
adaptation step trained with the encoder in the same AdamW group (same learning rate and weight decay), not a
post-hoc stage fitted after the retrieval.

### 16.2 Fixed adaptation settings (`nnknn_wide2.ADAPT_FIXED`)

- Hidden width \( H = \mathrm{round}(0.125 \cdot d_\text{block}) \) (32, 64 or 128 for `d_block` 256, 512, 1024): a
  small network next to the encoder; its first layer has \( 3 \cdot \text{dim} \cdot H \) weights. Dropout = the
  configuration's block dropout.
- Zero-initialised last layer (\( W_2 = 0, b_2 = 0 \)): at step 0 \( \delta = 0 \), so `bea` with the same seed has
  `be`'s encoder weights and gives `be`'s prediction and training loss (tested, within a numerical tolerance).
- \( a = -\ln(10^{-7}) \approx 16.118 \). At \( \delta = 0 \) each contribution puts \( e^{-a} / (1 + (C - 1)
  e^{-a}) \le 10^{-7} \) on each other class, the size of the \( 10^{-7} \) floor that `be`'s loss already adds, so
  the contribution is numerically `be`'s one-hot vote (prediction differences at most \( (C - 1) \cdot 10^{-7} \)). A
  larger \( a \) would saturate the softmax further and leave \( \delta \) almost no gradient; a smaller one would no
  longer reproduce `be` at step 0. A consequence, stated now: to change a vote, \( \delta \) has to grow to the order
  of \( a \), so classification can move more slowly than regression. On a synthetic 3-class test fixture (200
  cases, 2 steps per epoch, `lr` 3e-3) the largest change of a predicted probability was about \( 2 \cdot 10^{-7} \)
  after 100 epochs and 0.03 after 300; on the real tasks early stopping may end training before \( \delta \) acts. If
  `bea` ties `be` on classification, this parametrisation is the first suspect (a variant with \( \delta \) multiplied
  by \( a \) would be a new arm, not a change of this one).
- Top-K restriction, \( K = 256 \): \( \delta \) is computed for each member's \( K \) cases with the largest attention
  weight among the candidates the attention already uses (training: the step's sampled candidates, own case masked;
  inference: all stored cases, own case masked when query case ids are given); the remaining weight mass contributes
  with \( \delta = 0 \) (\( c = y_i \), or \( \mathrm{softmax}(a \cdot \mathrm{onehot}(y_i)) \)). The same rule holds
  in training and at inference. Reason: over all candidates the hidden layer has
  \( k \times B \times M \times H \) elements (on a 3,000-case task up to 16 x 1,000 x 2,600 x 128), too much memory
  and time per step; with \( K = 256 \) every candidate is adapted on tasks with at most 256 candidates. The history of
  each unit records `adapted_mass` per epoch, the mean share of the attention on the adapted cases.
- Memory: the first layer splits exactly into a query part \( (W_d + W_q) h_q \) and a case part \( (W_c - W_d) h_i \),
  so only the \( [k, B, K, H] \) hidden layer is formed, in query chunks of at most \( 2^{25} \) elements, each under
  activation checkpointing in training (chunked and unchunked predictions agree; tested). Expected extra peak GPU memory
  over `be` (estimate, not measured): about 1-1.5 GB.

### 16.3 Arm `bea`

`bea` (GPU arm, `run --arm bea`, family `nnknn_bea`, stage `s1`): the same 32 hyperparameter draws as `be`
(configuration \( j \) of `be` plus the fixed settings of 16.2; the configuration ids differ only by those settings,
and the family differs in the unit path `runs/t1/<study>/<task>/nnknn_bea/s1/<cid>/s<seed>`), the 16 Stage 1 tasks,
development seeds 20 and 21, the Stage 1 protocol of 9.1 (300 / 40, early stopping and best-state restore on half A,
cross-seed choice on half B, scored on half B), `be`'s run, timing and job path. File `stage1/bea.json`; no earlier
file changes. Retrieval interface: as `be`, plus per query the adapted prediction, `adapted_mass`, and on request
(`retrieve(..., contributions=True)`) each case's adapted contribution (the attention-weighted mean over the members of
\( c_{ji} \)), so that the prediction is \( \sum_i \bar w_i \bar c_i \) over named cases, each with an explicit
adaptation (tested).

### 16.4 Rule and rows (development-seed scoring rows)

- Rule: `bea` vs `be` (paired configurations, both pick-1 cross-seed choices) on all 16 tasks: GMR \( \le 0.98 \),
  keep `bea` and carry it to the evaluation seeds; otherwise H7 is not supported in this form.
- Pre-stated secondary reading: the same comparison on the 8 regression tasks (GMR \( \le 0.98 \): the adaptation
  step helps on regression); it does not decide. The 8 classification tasks are a reference row.
- Reference rows: `bea` vs `mnca_s1`, vs `tabpfn8_B`; `bea_top5` and `bea_selAB_top5` (sections 11 and 12, summary
  only, the same code as for `be`) vs `tabpfn8_B` and vs `be_top5` / `be_selAB_top5`, on all tasks and on the
  regression tasks.

Two of the four regression tasks that motivated H7 (body_fat, energy_efficiency) are not among the 16 Stage 1 tasks;
yacht and airfoil are. No result of this round is a win.

Cost (estimate, not measured): one sequential `--device cuda` line, 16 tasks x 2 seeds x 32 configurations = 1,024
units. The `be` screen took about 2 GPU-hours; `bea` is guessed at about twice that (the per-step adaptation work and
the recomputation under checkpointing), about 4 GPU-hours. `timing --arm bea --device cuda` first (the 3 timing
configurations on tabarena_363681, peak GPU memory recorded); the job line's estimate is the Stage 1 formula
(`config_seconds`, the `be` formula x 2) and, like `be`'s, overstates the measured cost.

## 17. Round 7: the Stage 2 comparison with the 3000-row training cap off (declared 2026-12-14, before any round-7 unit was run or any round-7 number was computed)

Status: exploratory, our choice of design under the owner's order of 2026-12-14 ("turn off the 3000-row cap and rerun
the experiments once, fast, no iteration"), not a PI decision. One pass; 3 evaluation seeds (50, 51, 52); every row of
this round is a descriptive reference: there is no decision rule and no claim of a win.

### 17.1 Scope

Only the Stage 2 final comparison (sections 14 and 15) on the test rows of the evaluation seeds. The cap is
`max_train: 3000` in the split options of 9 of the 29 T1 tasks (`configs/t1/allcase_fix_20261206/<task>.yaml`, copied
from `configs/t1/grid_transfer_20261013.yaml`; the tenth transfer dataset there, tabarena_363697, is not a T1 task).
`model.t1.data.make_splits` applies it after the validation rows are carved from the OpenML outer training rows: it
keeps `max_train` of the remaining training rows (random_state seed + 3, stratified for classification). Removing it
changes only the training part: the outer split, the validation rows (1/4 of the outer training rows) and the test rows
stay the same, and the preprocessing is again fitted on the training rows (now all of them).

Uncapped training rows (seeds 50 / 51 / 52, measured 2026-12-14 with `make_splits` without `max_train`):

| task | uncapped training rows | the cap binds |
|---|---|---|
| classification__tabarena_363681 | 6342 / 6342 / 6342 | yes |
| regression__tabarena_363631 | 26970 / 26970 / 26970 | yes |
| regression__tabarena_363686 | 6888 / 6888 / 6888 | yes |
| regression__tabarena_363693 | 22865 / 22864 / 22865 | yes |
| regression__tabarena_363705 | 10632 / 10631 / 10631 | yes |
| classification__tabarena_363623 | 2500 / 2499 / 2499 | no |
| classification__tabarena_363702 | 1595 / 1594 / 1595 | no |
| classification__tabarena_363704 | 2212 / 2211 / 2211 | no |
| classification__tabarena_363711 | 849 / 849 / 849 | no |

On the 4 tasks where the cap does not bind, `make_splits` never cut anything, so the uncapped split is the capped split
and the recorded units are the uncapped units; nothing is rerun there (`run` refuses those tasks and says why). The other
20 tasks have no cap and keep their recorded units. New units are therefore needed on 5 tasks.

### 17.2 Arms

Each `_full` arm differs from its parent ONLY in the cap: the same 32 configurations (same configuration ids, files
`stage2/<arm>.json`), the same evaluation seeds, the same training function and budget, early stopping and the
best-state restore on validation half A of the seed, the same selection code (rank by the mean of the half-A and
half-B ranks; `<arm>_top5` = mean test prediction of the best 5, `<arm>_pick1` = the best single configuration).

- `be_eval_full` (GPU; parent `be_eval`, section 14);
- `mnca_eval_full`, `tabm_eval_full`, `catboost_eval_full` (CPU, one thread; parents of section 15);
- `tabpfn8_full` (GPU; parent the S0-7 line `tabpfn8`): TabPFN v2, 8 estimators, no tuning, raw columns with ordinal
  categoricals as S0-7, on the uncapped training rows. TabPFN v2's documented regime is at most 10,000 training rows:
  when the training part is larger, it is fitted on 10,000 training rows drawn by `train_test_split(train_size=10000,
  random_state=<evaluation seed>, stratify=y for classification)`; otherwise on all of them. This draws on
  tabarena_363631, 363693 and 363705 (all regression, so unstratified); the unit records the rows used, the rows
  available and the digest of the drawn rows.

Units: `runs/t1/<study>/<task>/<family>/s2f/<cid>/s<seed>` (stage `s2f`, not the parents' `s2e`) and
`runs/t1/<study>/s2f_pfn/<task>/pfn8/s<seed>`; timing units under `s2timing/<task>/<arm>/`. No recorded unit is
touched. Every unit records the number of training rows it used (`n_train`), the capped count (`n_train_capped`), the
removed cap, the capped split digest, the test-row and validation-row digests and the ratio of the training-target
standard deviations (uncapped / capped; 1 for classification).

The all-case models attend over the case base: `be` trains on ModernNCA batches (at most 1024 queries, a sampled share
of all N cases as candidates) and predicts in chunks bounded by `EVAL_ELEMENTS`; ModernNCA-q evaluates in 1024-row
chunks. Neither is redesigned. A unit that cannot fit (for example out of GPU memory) fails and is recorded as failed
with the error; it is never silently capped, and the summary lists it in missing.csv with that reason.

### 17.3 Test rows and splits

At run time every round-7 unit loads the capped split too and requires equal validation and test index lists, the
capped training rows within the uncapped ones, and (evaluation seeds) the training-row count of 17.1; it stops
otherwise. The summary requires all round-7 units of a (task, seed) to agree on the uncapped split digest, the test-row
digest and the capped digest, and the recorded capped digest to equal the split digest of the capped units of the same
(task, seed); splits.csv lists these checks (split_kind `uncapped`).

Regression errors are RMSE of the train-standardised target: removing the cap changes the training mean and standard
deviation, so an uncapped error is on a slightly different scale than its capped parent's. Comparisons among uncapped
lines use their own scale; the cap-effect rows put the uncapped errors on the capped scale (error x sd_uncapped /
sd_capped).

### 17.4 Rows (`summarize --stage 2`, written only once a round-7 unit exists; all references)

- `be_eval_full_top5` vs each of `tabpfn8_full`, `catboost_eval_full_top5`, `tabm_eval_full_top5`,
  `mnca_eval_full_top5`, on (a) the 9 capped tasks with the cap off, (b) the 5 tasks where the cap binds, (c) all 29
  tasks, and (c) split into classification and regression. In (a) and (c) a `_full` line takes the capped parent's
  cells on the tasks where the cap does not bind or there is no cap (identical splits there); a line enters these
  scopes only when it is complete on every binding task.
- Cap effect per method: `<arm>_full_top5` vs `<arm>_top5` and `tabpfn8_full` vs `tabpfn8` on the 5 binding tasks
  (all, classification, regression), regression errors on the capped scale.
- per_task.csv and cells.csv carry the new lines' errors (with `cap = off` and the capped-scale mean); missing.csv lists
  missing round-7 cells as before.

### 17.5 Cost (estimates, not measured; `timing --arm <arm>` first: it times the arm on the uncapped
regression__tabarena_363631, seed 20, records peak GPU memory and process RSS, and prints the formula total scaled by the
measured ratio)

The estimate is the parent's unit estimate x (uncapped / capped training rows) ^ p, p = 2 for the all-case models
(be, ModernNCA-q: N / 1024 batches per epoch, each against a share of all N cases) and p = 1 for TabM and CatBoost;
TabPFN 30 s + 0.02 s per training row used per seed.

| arm | job lines | estimate |
|---|---|---|
| `be_eval_full` | 1 sequential `--device cuda` line | about 32 GPU-h (quadratic guess; likely an overstatement, as the GPU is far from busy on 3000 rows) |
| `tabpfn8_full` | 1 sequential `--device cuda` line | about 1 GPU-h |
| `mnca_eval_full` | 303 CPU lines (one unit is about 7 h on tabarena_363631) | about 1,270 CPU-h |
| `tabm_eval_full` | 45 CPU lines | about 116 CPU-h |
| `catboost_eval_full` | 15 CPU lines | about 4 CPU-h |

## 18. Round 8: secondary metrics of the Stage 2 comparison (declared 2026-12-15, before any round-8 number was computed)

Status: the owner's decision of 2026-12-15 ("add all of these as secondary metrics to the final comparison"); the
definitions, unit layout and table layout below are our choice, exploratory, not a PI decision. The primary metrics
stay as they are (classification error = 1 - accuracy, regression RMSE of the train-standardised target, GMR and W/T/L
of sections 14, 15 and 17); nothing in this round changes a primary row, a recorded unit or a running job. Every
round-8 row is descriptive: no decision rule, no claim of a win. Tool `tools/t1_sota_metrics.py` (`inspect`,
`retrieval`, `summarize`), tests `tests/test_t1_sota_metrics_20261215.py`.

### 18.1 Lines

Capped (sections 14, 15): `be_eval_top5`, `be_eval_pick1`, `tabpfn8`, `catboost_eval_top5`, `catboost_eval_pick1`,
`tabm_eval_top5`, `tabm_eval_pick1`, `mnca_eval_top5`, `mnca_eval_pick1`. Cap off (section 17, the 5 binding tasks):
the same lines with `_full` (`tabpfn8_full`), wherever units exist. Members and the pick-1 choice are exactly those of
`tools/t1_sota_stage2.select_cells` (the ranking on the seed's validation halves A and B); top-5 lines average the
members' test probabilities (classification) or predictions (regression) exactly as the primary top-5 does. Capped and
cap-off lines are kept apart (cap-off rows only on the binding tasks, each line on its own target scale).

### 18.2 Prediction metrics (per task and evaluation seed, on the test rows)

Classification (probabilities p [n, C], labels y):
- accuracy = share of rows with argmax_c p = y; EM (exact match) is reported too and equals accuracy for
  single-label classification (one label per row);
- ROC-AUC: binary C = 2: AUC of p[:, 1] against y = 1; multiclass: one-vs-rest macro AUC = mean over the classes c
  present in the test rows with at least one positive and one negative row of AUC(p[:, c], y = c); classes absent from
  the test rows are skipped (their count is recorded). AUC is the Mann-Whitney statistic with ties counted 1/2. The
  recorded probabilities are used as they are (no clipping);
- log-loss = mean of -ln p'[y], p' = p clipped below at 1e-7, then each row renormalised to sum 1.

Regression (train-standardised target, the scale of the primary RMSE): RMSE (the primary number, repeated), MAE =
mean |pred - y|, R^2 = 1 - sum (pred - y)^2 / sum (y - mean_test(y))^2 (mean over the test rows of that seed).

Source: the recorded test predictions only (be_eval / native units: array `test_prediction`; TabPFN units: state
`predictions["test"]`); nothing is refitted. A line whose top-5 or pick-1 has a member without a finite test prediction
(primary cell inf) has no secondary cell: it is listed in `metrics_missing.csv` with that reason.

### 18.3 Retrieval metrics (test queries against the training cases)

Lines: `be_eval_top5`, `be_eval_pick1`, `mnca_eval_top5`, `mnca_eval_pick1` (and `_full`), and the reference `knn`
(`knn_full` on the uncapped split): plain Euclidean distance on the standardised / encoded inputs `make_splits`
produces (`data.X_train`, `data.X_test`), no learning. Not applicable (no retrieval step, no proxy invented):
`tabpfn8`, `catboost_eval_*`, `tabm_eval_*` and their `_full` lines.

Ranking of the N training cases for a query:
- be: the mean attention over the members of the configuration (`WideCBR2.retrieve(X)["weights"]`), computed in the
  log domain as logsumexp_j log_softmax_j - ln k (the same order, no underflow); top-5: the mean over the 5
  configurations of their mean attention (the weights whose label average is the top-5 prediction);
- mnca: ModernNCA's own neighbour weights softmax(-||e(q) - e(i)|| / T) over the training cases (its evaluation step);
  top-5: the mean over the 5 configurations of these weights;
- knn: ascending Euclidean distance.
Ties are broken by the lower training-row index. The weights are recomputed from the recorded weights (forward pass
only, eval mode) for the pick-1 configuration and the top-5 members only; each unit's label average of its recomputed
weights is compared with its recorded test prediction (the largest absolute difference is recorded; above 1e-2 the
unit stops as "not the recorded model").

Relevance (a PROXY: a case with the same label, or a close target, is not the same as a case useful for the query):
- classification: case i is relevant to query q when y_i = y_q; gain g_i = 1 if relevant, else 0;
- regression (train-standardised units): relevant when |y_i - y_q| <= 0.25; graded gain g_i = max(0, 1 - |y_i - y_q|).

Per query, K in {1, 5, 10}:
- Precision@K = relevant cases among the top K / K;
- Hits@K = 1 if any of the top K is relevant, else 0;
- MRR = 1 / rank of the first relevant case in the ranked list of ALL N training cases (list length N), 0 when no
  training case is relevant;
- Recall@K = relevant among the top K / number of relevant training cases (standard definition; undefined and left out
  of the mean for a query with no relevant case, the count is recorded). It is small by construction when many cases
  are relevant (for example a frequent class);
- nDCG@K = DCG@K / IDCG@K, DCG@K = sum_{r=1..K} g_(r) / log2(r + 1) over the ranked cases, IDCG@K the same sum over the
  K largest gains among ALL N training cases (the ideal ranking over all cases); undefined (left out, counted) when
  IDCG@K = 0.
A unit's value is the mean over its test queries; a task's value the mean over the 3 evaluation seeds.

Units (new paths only): `runs/t1/<study>/s2m/<task>/<arm>/s<seed>`, arm in `be_eval`, `mnca_eval`, `knn`,
`be_eval_full`, `mnca_eval_full`, `knn_full`; each holds per-query metric arrays of its lines, the top-10 case
indices and weights per line, the member configuration ids and the identities of the units it read. No existing unit
is written.

### 18.4 Tables (`summarize`, reads runs/ only, writes `results/t1/<study>/stage2/metrics_per_task.csv`,
`metrics_comparisons.csv`, `metrics_missing.csv`, `metrics.md`)

Per-task means over the 3 seeds for every line and metric. For each secondary metric, be vs each baseline:
`be_eval_top5` vs `tabpfn8`, `catboost_eval_top5`, `tabm_eval_top5`, `mnca_eval_top5`; `be_eval_pick1` vs `tabpfn8`,
`catboost_eval_pick1`, `tabm_eval_pick1`, `mnca_eval_pick1`; retrieval: `be_eval_top5` vs `mnca_eval_top5` and `knn`,
`be_eval_pick1` vs `mnca_eval_pick1` and `knn`; the same with `_full` on the binding tasks. Scopes: all,
classification, regression (a metric defined for one task type only gets that scope).
- Error-like metrics (log-loss, MAE, 1 - AUC, 1 - R^2, RMSE as a reference): W/T/L on the per-task seed means (tie
  |d| <= 1e-9) and the GMR of `tools/t1_pair_gate.compare` (per task the mean over seeds of ln(A / B), geometric mean
  over tasks; no offset: a task with a zero value on either side is left out of the GMR and counted as not finite).
- Bounded scores (accuracy / EM, AUC, R^2, Precision@K, Hits@K, MRR, Recall@K, nDCG@K): W/T/L (higher is better, tie
  |d| <= 1e-9) and the mean over tasks of the difference A - B of the seed means.
A cell enters a comparison only with all 3 seeds on both sides. Missing inputs (no unit, an incomplete arm, a
not-applicable method) are listed in `metrics_missing.csv`, never dropped silently.

## 19. Round 9: the matched all-case retest (declared 2026-12-16, before any round-9 unit was run or any round-9 number was computed)

Status: exploratory, our choice, not a PI decision. Plan: `reports/2026-12-16-replan-after-heuzi-findings.md`, which
follows Heuzi's findings of 2026-12-15 (`main/reports/nnknn_research_findings_2026-12-15.md`, sections F1 to F10).
Already read when this was declared: the round-4 rows (`be_eval_top5` vs the recorded `ac`, all 29 tasks: 26/0/3, GMR
0.7008; `be_eval_pick1` vs `ac`: 22/0/7, GMR 0.7206; Zebra mean test errors `ac` 0.3333 / 0.3864, `be_eval_top5` 0.0
/ 0.0152), and Heuzi's Zebra and Wine / Yacht results (F9, F10), which used another validation protocol and other
seeds. Nothing of rounds 4 to 8 changes: no earlier file, unit key, unit config or summary number. Tool:
`tools/t1_sota_stage2.py` (through `tools/t1_sota_gap.py`); tests `tests/test_t1_sota_stage2_r9_20261216.py`.

### 19.1 Hypotheses (descriptive; no claim of a win)

- H-F2: part of the 0.7008 ratio of `be_eval_top5` over the recorded `ac` comes from the protocol (one configuration
  per task chosen on the development seeds with all validation rows for early stopping, against 32 configurations
  ranked per evaluation seed and five of them averaged), not from the architecture. Under the same protocol the ratio
  `be_eval_top5 / ac_eval_top5` (and `be_eval_pick1 / ac_eval_pick1`) is the part that remains.
- H-AUD: AC-Audit (`nnknn_aa_all_i`: positive normalised glocal weights, log-space classification loss, centred
  case-bias penalty, audited locality on regression, ID-only leave-one-out) on the same 32 grid points changes that
  ratio further (`aca_eval` vs `ac_eval`).
- H-LT (F2.3, F9, F10): a low temperature needs a higher learning rate; on the small tasks, the grid with temperature
  0.05 and learning rates 0.05 / 0.1 (and 16 weight sets) lowers the error of both models, most visibly on Zebra.
- H-CUT (F4, F9): on Zebra the ID-or-distance cutoff changes nothing on identical splits (same predictions).
- H-SETS (F7): more glocal weight sets than 4 lower the error of a single selected configuration.

### 19.2 Arms (CPU, one torch thread, `run --arm <arm>`)

| Priority | Arm | Family | Grid (declared order = tie order) | Tasks | Units |
|---|---|---|---|---|---:|
| 1 | `ac_eval` | `nnknn_ac` | the 32 points of `stage1/ac.json` (same ids, same order): representation {raw, mlp} x lr_case {0.001, 0.01} x sets {1, 4} x tau {0.25, 0.5, 1, 2}, top_k 10 | all 29 | 2,784 |
| 1 | `aca_eval` | `nnknn_aa_all_i` | the same 32 points plus the task's penalties (below) | all 29 | 2,784 |
| 2 | `ac_lt` | `nnknn_ac` | representation {raw, mlp} x lr_case {0.01, 0.05, 0.1} x sets {1, 4, 16} x tau {0.05, 0.5} = 36 | 18 small | 1,944 |
| 2 | `aca_lt` | `nnknn_aa_all_i` | the `ac_lt` grid plus the task's penalties | 18 small | 1,944 |
| 2 | `aca_cut` | `nnknn_aa_all` (ID or distance below 1e-8) | the `aca_lt` grid and penalties | zebra, zebra_special | 216 |
| 3 | `aca_s1`, `aca_s4`, `aca_s8`, `aca_s16`, `aca_s32` | `nnknn_aa_all_i` | sets fixed at 1, 4, 8, 16, 32; tau {0.05, 0.25, 1} x lr_case {0.01, 0.05}, raw = 6 each | 18 small | 324 each |

Files: `stage2/<arm>.json` (grid, task list, per-task penalties, comparison rows, unit path); no earlier file
changes. Units: `runs/t1/<study>/<task>/<family>/s9_<arm>/<cid>/s<seed>`, each arm under its own stage, so two arms
never share a unit even where their grids overlap. Units trained twice (identical parameters under two stages):
`ac_lt` and `ac_eval` share 4 grid points (lr_case 0.01, tau 0.5, sets 1 / 4, raw / mlp) on the 18 small tasks, 216
units; `aca_lt` and `aca_eval` the same 4, 216 units; `aca_s1`, `aca_s4` and `aca_s16` each share 2 points with
`aca_lt` (tau 0.05, lr_case 0.01 / 0.05), 324 units; `aca_s1` and `aca_s4` each share 2 points with `aca_eval` (tau
0.25 / 1, lr_case 0.01), 216 units. In all 972 units, about 30 CPU-h by the estimate of section 19.6; each such pair is
a free check of run-to-run variation, not a second sample of the same cell. cid = `config_id` of the unit's full parameters (with the penalties for the audited arms; for
`ac_eval` exactly the ids of `stage1/ac.json`).

Per-task penalties (the audited arms): `lambda_case_bias` on every task and `lambda_expdist` on regression tasks, as
selected by the audit (`configs/t1/audit_ablate_20261208/<task>__p2.yaml`, `grids.nnknn_aa_all_i`, single values;
`aca_cut` takes the same values, which on both Zebra tasks equal that file's `nnknn_aa_all` entry). Every parameter
list passes `model/t1/audit_ablate.check_parameters` (tested on every task).

Small tasks: the tasks with at most 1,100 training rows in the size table of `tools/t1_audit_ablate.SIZES` (derived in
code, `t1_sota_stage2.small_tasks`). The table gives **18** tasks, not the 17 the plan states: classification balance,
breast_cancer, digits (1,077 rows), iris, tabarena_363614, tabarena_363626, tabarena_363711, wine, zebra,
zebra_special; regression airfoil, body_fat, diabets, energy_efficiency, student_performance, tabarena_363625,
tabarena_363675, yacht. A threshold of 1,000 would give the 17 without digits; the rule as written (1,100) is used
(open choice 6 of section 19.5; the plan's text was corrected to 18 on 2026-12-16, before any unit ran).
11 of the 18 were not used in development (balance, breast_cancer, iris, wine, zebra, zebra_special, body_fat,
diabets, energy_efficiency, student_performance, tabarena_363675).

Later arms (priority 4, F8): one vote per weight set (`acv_s1`, `acv_s8`, `acv_s16`) and a uniform mixture (`acu_s8`,
`acu_s16`), each one `add_r9` entry (the same 6 configurations per count, the 18 small tasks, comparison rows against
`aca_sK`), declared in section 19.7 before any of their units ran. Adding an arm changes no `stage2/<arm>.json` file
of the arms above.

### 19.3 Protocol (fixed now; exactly the recorded `be_eval` protocol of section 14)

Evaluation seeds 50, 51, 52 only (`run` refuses others). Each unit: 300 epochs, patience 40, early stopping and the
best-state restore on validation half A of its own seed (`t1_sota_stage1.fit_family` -> `t1_grid_search.fit_candidate`
with `nnknn_core_settings`: batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10); the validation prediction is
scored on all / A / B, the test prediction and target are recorded. Selection per task and seed: be_eval's code
(`eval_ranking`, `select_cells`): mean of the rank on half A and the rank on half B (error, loss, declared order),
ties by the half-B error, then declared order; `<arm>_top5` = mean test prediction of the best 5, `<arm>_pick1` = the
best single configuration. No test row and no other seed is read to rank. A fit stopped by non-finite values (the
family's `NonFiniteLoss`, or a ValueError / RuntimeError / FloatingPointError whose message names "nan", "inf",
"infinity", "non-finite" / "nonfinite" or "not finite" as whole words; any other exception is not a divergence), without
a finite validation criterion, or with a non-finite validation prediction is recorded with inf scores (left out of
the ranking; a kept member without a finite test prediction makes the cell inf, as in sections 11 and 12). Any other
exception is a failed unit (recorded by the tracking module, listed by `run`, missing in the summary).

### 19.4 Comparisons and readings (`summarize --stage 2`; round-9 files `r9_*.csv` and a section of `summary.md`, written only when a round-9 unit exists)

Rows (A / B, W/T/L and GMR of `tools/t1_pair_gate.compare`, as section 14): every round-9 line against
`be_eval_top5` / `be_eval_pick1` with the same k, against the recorded `ac` (and `ac_rf` for the 29-task arms);
`aca_eval` vs `ac_eval`; `ac_lt` vs `ac_eval`; `aca_lt` vs `aca_eval` and vs `ac_lt`; `aca_cut` vs `aca_lt`; each
`aca_sK` vs `aca_s4`; and `be_eval_top5` / `be_eval_pick1` over `ac_eval` and `aca_eval` (F2). A comparison uses the
tasks both lines cover. Scopes: all, classification, regression, tasks not used in development, without zebra (the
tasks minus zebra and zebra_special: 27 for the 29-task arms, 16 for the small arms), and each seed alone. The earlier
tables and their pinned scopes are unchanged. Further tables: per-seed errors and predicted class counts on the two
Zebra tasks for every round-9 line, be_eval's lines and the recorded `ac` (error only), with the test label counts;
`aca_cut` vs `aca_lt` per grid point and seed (share of equal predicted classes, largest absolute prediction
difference, error difference); the selected configurations (tau, lr_case, sets, representation of every pick-1 and
top-5 member, with tallies); measured fit seconds, best epoch, epochs run and divergence per unit and arm. An arm
without units gives absent rows; an arm with missing units is reported incomplete and the summary exits with code 2.

Pre-stated readings (descriptive only, our thresholds):
- F2: the remaining share is `be_eval_top5 / ac_eval_top5` and `be_eval_pick1 / ac_eval_pick1` (all 29 and without
  zebra), set beside the recorded 0.7008 and 0.7206.
- F7: a set count is better than 4 when its `pick1` GMR against `aca_s4_pick1` is below 0.98 on the 18 small tasks.
  Priority 3 (and 4) is read on `pick1` first (their rows are listed pick-1 first); their `top5` rows are references.
- F8 (when its arms exist): votes help when `acv_sK_pick1 / aca_sK_pick1` is below 0.98 for K = 8 or 16; `acv_s1` must
  equal `aca_s1` up to numerical noise.
No other threshold; nothing here is a claim of a win. Coverage (added 2026-12-16, before any unit ran): a rule is
read only on scope "all" with the three seeds, and its verdict is "incomplete" unless every task both lines are
declared on (18 for F7 and F8) has all three seeds on both lines and a finite log-ratio; the other scopes (per type,
not used in development, without zebra, each seed) carry no verdict.

### 19.5 Open choices for the PI (working choices used here)

1. Protocol of the matched retest: be_eval's (stop on half A, rank on both halves; used here, so `be` is not
   retrained) or the one of F9 (stop and rank on all validation rows; needs `be` retrained).
2. Which 32 candidates AC-Audit gets in the matched comparison: the original grid (used here, `aca_eval`) or one with
   temperature 0.05 and learning rates 0.05 / 0.1 (covered only on the small tasks by `aca_lt`).
3. Whether seeds 53 to 55 are added to the evaluation seeds (not here: `run` accepts 50-52 only).
4. Penalty source of the audited arms: the audit's phase-2 selections (`<task>__p2.yaml`, `grids.nnknn_aa_all_i`;
   used here) or its phase-3 final arm `nnknn_aa_all_fin` (audit DECLARATION, phase 3). The phase-2 values were
   selected in the audit's own context (its F4 note), not under this protocol or the low-temperature grid.
5. Penalty of the set-count arms (`aca_sK`, and `acv_sK` / `acu_sK`): the task's own audit penalty (used here; e.g.
   zebra 1.0, zebra_special 10.0) or the centred penalty of 100 that Heuzi's F7 diagnostic used.
6. The small-task rule: at most 1,100 training rows (18 tasks, digits included; used here) or 1,000 (the 17 the plan
   first named). Changing it after a unit exists means new arms.

### 19.6 Jobs and cost (estimates, not measured)

`jobs --arm <arm> --out FILE.jsonl`: supervisor-queue CPU lines, one per task, seed and chunk of configurations
(`--configs lo:hi --device cpu --threads 1`), each at most about 3 estimated hours. Per unit: the task's recorded
r760 `nnknn_ac` fit seconds (`t1_audit_ablate.SIZES`, the recorded winner at 300 / 40, one thread) x 1.3 (the Stage 1
margin) x 1.6 for the audited families (`SLOW_ALL`). No fit was ever recorded with lr_case 0.05 / 0.1, 16 or 32 sets,
or tau 0.05: those estimates are unmeasured, and higher learning rates select later epochs (F9: best epochs 71-278 at
lr 0.05 against 1 at lr 0.01 on Zebra (b)), so the low-temperature arms may cost more. `jobs --arm <arm> --timing`
gives one short line first: `timing --arm <arm>` runs the first, middle and last grid points on one task (the arm's
task with the largest estimate at or below 150 s; seed 50) as ordinary units of the arm (reused by the run lines)
and prints measured against estimated seconds and the scaled arm total.

| Arm | Tasks | Configurations | Units | Job lines | Estimated CPU-h | Timing task |
|---|---:|---:|---:|---:|---:|---|
| `ac_eval` | 29 | 32 | 2,784 | 138 | 212.8 | regression__airfoil |
| `aca_eval` | 29 | 32 | 2,784 | 171 | 340.5 | classification__tabarena_363626 |
| `ac_lt` | 18 | 36 | 1,944 | 57 | 41.2 | regression__airfoil |
| `aca_lt` | 18 | 36 | 1,944 | 63 | 66.0 | classification__tabarena_363626 |
| `aca_cut` | 2 | 36 | 216 | 6 | 1.1 | classification__zebra_special |
| `aca_s1` ... `aca_s32` | 18 | 6 each | 324 each | 54 each | 11.0 each (55.0) | classification__tabarena_363626 |
| total | | | 11,292 | 705 | 716.4 | |

Everything runs on the r760 CPU; no GPU. Peak memory per line at most 6 GB (1.5 x the recorded process RSS).

### 19.7 Priority 4 (F8): one vote per weight set, and the uniform mixture (declared 2026-12-16, before any of their units was run)

Status: exploratory, our choice, not a PI decision. Family module `model/t1/audit_vote.py`, dispatched by
`tools/t1_grid_search.py` (`fit_candidate`, `prediction`) and reloaded by `audit_vote.from_state` (also in
`t1_sota_stage1.screen_model`). Both families take exactly the parameters, switches and checks of `nnknn_aa_all_i`
(ID-only leave-one-out, positive normalised glocal weights, log-space classification loss, centred case-bias penalty,
audited locality on regression), and the mixing coefficients G are frozen at their uniform start:
- `nnknn_aa_vote`: each weight set s retrieves alone (distance with its own pattern P_s, attention softmax over the
  eligible cases of (b_n - d_s) / tau); the S attentions are averaged, so the prediction is the mean of the S per-set
  predictions; the classification loss is -log of the averaged true-class probability, the regression loss the MSE of
  the averaged prediction; the audited locality is computed per set and averaged.
- `nnknn_aa_umix`: one retrieval with the uniform mixture W_n = (1/S) sum_s P_s for every case (the control that keeps
  mixing before retrieval but removes the case-specific mixing).
At one set both equal `nnknn_aa_all_i` up to float rounding (tested on training curves, predictions and gradients;
not bit for bit: the vote computes distances as one matrix product, and gradient entries of the squared distances
below 1e-30 are dropped in the backward pass for speed).

| Priority | Arm | Family | Grid | Tasks | Units |
|---|---|---|---|---|---:|
| 4 | `acv_s1`, `acv_s8`, `acv_s16` | `nnknn_aa_vote` | the `aca_sK` grid at K = 1, 8, 16 (tau {0.05, 0.25, 1} x lr_case {0.01, 0.05}, raw) plus the task's penalties | 18 small | 324 each |
| 4 | `acu_s8`, `acu_s16` | `nnknn_aa_umix` | the `aca_sK` grid at K = 8, 16 plus the task's penalties | 18 small | 324 each |

Each arm has the same parameter lists (and therefore the same cids) as its `aca_sK`, under its own stage
`s9_<arm>`; protocol, selection, divergence rule and records are those of section 19.3.

Comparison rows (pick-1 first; added to the rows of section 19.4): `acv_sK` vs `aca_sK` (K = 1, 8, 16), `acv_sK` vs
`acu_sK` and `acu_sK` vs `aca_sK` (K = 8, 16), plus every line against `be_eval` with the same k and the recorded `ac`,
in the scopes of section 19.4. Further table `r9_agree.csv`: `acv_s1` against `aca_s1` per task, seed and grid point
(share of equal predicted classes, largest absolute test-prediction difference, both test errors and their difference,
both fit seconds and best epochs), summarised in one line of the round-9 section. Fit seconds per arm are in the
round-9 cost table and `r9_fit.csv`.

Pre-stated readings (descriptive, our thresholds): votes help when `acv_sK_pick1 / aca_sK_pick1` is below 0.98 for K =
8 or 16 on the 18 small tasks; `acu_sK` separates averaging after retrieval (`acv_sK` vs `acu_sK`) from the loss of
case-specific mixing (`acu_sK` vs `aca_sK`); `acv_s1` must equal `aca_s1` up to numerical noise (a different selection
there is noise in the training run, not an effect). Read on `pick1` first; the `top5` rows are references.

Cost (estimates, not measured; same formula as section 19.6). `acu_sK` costs about as much as `nnknn_aa_all_i`
(slow factor 1.6). The vote's per-set work grows with S x batch x cases and dominates on low-dimensional tasks, so a
single check at D = 345 (about 0.59 s per batch for the vote against 0.56-0.60 s for `nnknn_aa_all_i`, N = 1,100, S =
16, tau 0.05) does not represent the small tasks: a one-thread synthetic check (N = 1,000, tau 0.05) measured the vote
at 3.2 x `nnknn_aa_all_i` for S = 8 (D = 20), 3.9-6.0 x for S = 16 (D = 8-20) and 1.7 x for S = 16 at D = 100. The
vote's factor is therefore 1.6 x max(1, 0.4 S) (`t1_sota_stage2.vote_slow`: 1.6, 5.12, 10.24 at S = 1, 8, 16), which
also sizes its job chunks (corrected 2026-12-16, before any unit ran; the factor is not part of any unit config). On
classification the vote builds its per-set attentions without gradient tracking (the log-space loss reads only the
scores; same values).

| Arm | Tasks | Configurations | Units | Job lines | Estimated CPU-h | Timing task |
|---|---:|---:|---:|---:|---:|---|
| `acv_s1` | 18 | 6 | 324 | 54 | 11.0 | classification__tabarena_363626 |
| `acv_s8` | 18 | 6 | 324 | 57 | 35.2 | regression__diabets |
| `acv_s16` | 18 | 6 | 324 | 63 | 70.4 | classification__zebra_special |
| `acu_s8`, `acu_s16` | 18 | 6 each | 324 each | 54 each | 11.0 each (22.0) | classification__tabarena_363626 |

With section 19.6: 12,912 units, 987 job lines, about 855 CPU-h in all round-9 arms. Run `jobs --arm <arm> --timing`
first, as for the other round-9 arms; if the measured ratio of `acv_s8` or `acv_s16` is far from 1, its factor can be
corrected and its run lines regenerated before they are queued (the factor is in no unit config).

Diagnostics of the vote: the keys it shares with `nnknn_aa_all_i` (`distances`, the `w_*` weight summaries,
`test_top1_not_nearest_share`, `test_pairs_collapsed_nondup`) describe the mean distance and the mean pattern, not a
retrieval the vote performs; they are not compared across families (no round-9 table reads them).
