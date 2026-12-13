# sota_gap_20261213_r760: Stage 0 diagnostic probes of the SOTA-gap plan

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
