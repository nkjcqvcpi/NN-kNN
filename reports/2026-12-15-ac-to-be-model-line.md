# From `ac` to `be`: how the retrieval core changed, and what it gained and lost (2026-12-15)

Status: exploratory. Every choice described here was our choice, not a PI decision. Nothing in this document is a
confirmatory result. The 29 T1 tasks were all used during development, so no number here may be called a win. The
choice of the main model, the venue and the positioning belong to the PI; this document does not make them.

Audience: the PI and co-authors. The document assumes familiarity with NN-kNN and CBR. It does not assume that the
reader followed this week's experiments.

Sources (all paths relative to `neural-cbr/`): the declaration `configs/t1/sota_gap_20261213/DECLARATION.md`
(sections 1-18), the model code `model/t1/allcase_fix.py` (`ac`), `model/t1/nnknn_wide.py` (`wide`),
`model/t1/nnknn_wide2.py` (`wide2`, `be`, `bea`), `model/t1/modernnca_baseline.py` (the vendored ModernNCA pieces),
`model/t1/allcase_pair_adapter.py` and `model/t1/pairwise_training.py` / `pairwise_adaptation.py` (the pair
random-forest adapter), the tools `tools/t1_sota_stage1.py`, `tools/t1_sota_stage2.py` and `tools/t1_pair_gate.py`, the
result files under `results/t1/sota_gap_20261213_r760/` (`summary.md` for Stage 0, `stage1/`, `stage2/`), and the
diagnosis plan `../reports/2026-12-13-nnknn-vs-sota-diagnosis.md`. Every formula below was read in the code; every
number was read in a result file (or counted from one, which is said where it happens). Where the code and a written
description disagree, the code is followed and the disagreement is stated.

---

## 1. Summary

The NN-kNN all-case core `ac` predicts a label as an attention-weighted vote of all stored cases, where the attention
comes from a per-case bias minus a per-feature, per-case weighted distance. In earlier studies (evaluation seeds), the
`ac` core alone trailed CatBoost, TabM and TabPFN v2 (GMR 1.18, 1.34, 1.47); the best earlier pipeline, F retrieval
plus the pair random forest (`pairrf_F`), was ahead of CatBoost (GMR 0.913) and behind TabM, ModernNCA and TabPFN v2
(section 3.3). The Stage 0 probes pointed away from the reuse stage and
towards the retrieval core: a local linear correction, cross-fitting of the adapter and an extra "no adapter" option
did not help, and the pair random-forest adapter gave no gain on top of ModernNCA's stronger retrieval. We therefore
replaced the core in four steps. `wide` put a learned encoder with periodic numeric embeddings (PLR) in front of one
Euclidean distance. A code reading then found that `wide` differed from ModernNCA in eight ways and that the ModernNCA
reference we had compared it with was leaky; `wide2` made every difference a switch set to ModernNCA's choice, and a
parity arm showed the two implementations at parity under one protocol. `be` turned `wide2` into a shared-weight
ensemble of 8 or 16 members (TabM-mini style), and this was the largest single step on the development seeds. `bea`
added a jointly trained per-case adaptation term to `be`; it did not pass its rule and was not carried forward. On the
evaluation seeds `be` (top-5 averaged) has lower error than `ac` (GMR 0.7008) and than `ac` plus the pair adapter (GMR
0.8658), is level with TabPFN v2 overall (GMR 0.9973) but behind it on regression (GMR 1.0385), and is level with TabM
and slightly ahead of ModernNCA when both baselines get the same selection and averaging treatment. It does not beat
all baselines. The gain came with a structural cost: `wide`, `wide2`, `be` and `bea` keep NN-kNN's case activation and
label vote, but they no longer have its per-feature distance or its per-case feature weights.

| model | what it adds over the previous one | question it answered | headline number (A vs B, GMR A/B, W/T/L) | verdict by its pre-stated rule |
|---|---|---|---|---|
| `ac` | (starting point) all-case NN-kNN: per-feature distance with per-case feature weights, per-case bias, softmax attention over all cases, label vote | where does NN-kNN stand, and why does it trail | `ac` + pair RF (rf4) vs TabPFN v2, development validation: 1.0768, 7/3/19 | no rule (Stage 0 reference) |
| `wide` | a learned encoder (PLR-lite numeric embeddings, linear layer, MLP blocks, BatchNorm) and one Euclidean distance in embedding space replace the per-feature distance and the per-case feature weights | does representation capacity explain the gap (H1)? | `wide` vs `ac`: 0.8942, 11/1/4; `wide` vs fair ModernNCA (`mnca_s1`): 1.0300, 7/0/8 | S1-1 rule (a) `wide_rf` vs `ac_rf` 0.9260: keep; factorial: PLR 0.8578 and width 0.8695 are components, regularisation 1.0357 is not shown |
| `wide2` | eight corrections that align every switch with ModernNCA-q (quantile inputs, ModernNCA block, final BatchNorm rule, batches and candidates, separate encoder passes, classification loss, lazy bias update, narrower search space) | is `wide` a faithful ModernNCA-style core, and how does it compare under one protocol? | `wide2` vs `mnca_s1`: 0.9832, 7/1/7; parity arm `wide2_par` vs `mnca_s1_w`: 1.0033, 5/1/9 | parity rule (0.97 to 1.03): at parity |
| `be` | a shared-weight ensemble of 8 or 16 members on `wide2`: one multiplicative adapter vector per member on the encoder input, everything else shared; prediction = mean over members of attention-weighted labels | does a TabM-style shared-weight ensemble help a neighbour model (H3)? | `be` vs `wide2`: 0.8686, 12/2/2; `be` vs `mnca_s1`: 0.8743, 13/0/2; `be` vs TabPFN v2: 1.0506, 6/2/8 | ensemble rule (GMR at most 0.98): keep |
| `bea` | a per-case adaptation term trained jointly with the retrieval: each case contributes \( y_i + \delta_\theta(q, i) \) on the top-256 cases | can an adaptation term move predictions off the neighbours' label range (section 16 "H7")? | `bea` vs `be`: 1.0298, 9/3/4 (regression 1.0719, 5/0/3; classification 0.9893, 4/3/1) | rule (GMR at most 0.98): not supported, not carried forward |

Source: `results/t1/sota_gap_20261213_r760/summary.md` (first row), `stage1/summary.md` (other rows).

Caveat on the `ac` row (DECLARATION section 2). The base `ac` core is the fixed `allcase_fix_20261206` winner, chosen
earlier on the validation rows of the same development seeds, and every Stage 0 core early-stopped on all validation
rows, the rows it is scored on. Its absolute errors are therefore optimistic and not comparable with evaluation-seed
numbers. Stage 1 and later units stop on half A, so the `ac` headline is not on the same footing as the later rows.

Final comparison on the evaluation seeds (Stage 2, test rows, `be_eval_top5` as A):

| B | all tasks | classification | regression | 13 tasks outside the development screen |
|---|---|---|---|---|
| TabPFN v2 (no tuning) | 0.9973 (10/2/17) | 0.9550 (6/2/6) | 1.0385 (4/0/11) | 1.0023 (4/2/7) |
| CatBoost, same treatment | 0.8474 (18/2/9) | 0.7048 (10/2/2) | 1.0063 (8/0/7) | 0.8040 (6/2/5) |
| TabM, same treatment | 0.9902 (15/3/11) | 0.9664 (9/3/2) | 1.0130 (6/0/9) | 1.0286 (2/3/8) |
| ModernNCA-q, same treatment (28 tasks) | 0.9761 (18/2/8) | 0.9769 (8/2/3) | 0.9754 (10/0/5) | 1.0041 (5/1/7) |
| `ac` (retrieval only) | 0.7008 (26/0/3) | 0.5464 (13/0/1) | 0.8841 (13/0/2) | 0.5810 (10/0/3) |
| `ac` + pair RF | 0.8658 (25/1/3) | 0.7892 (12/1/1) | 0.9440 (13/0/2) | 0.8341 (9/1/3) |

Source: `results/t1/sota_gap_20261213_r760/stage2/summary.md` (also `stage2/comparisons.csv`).

---

## 2. Setting and how to read the numbers

**Tasks.** There are 29 T1 tasks: 14 classification and 15 regression. Nine TabArena tasks carry a training cap of
3,000 rows (`max_train: 3000`); the cap removes rows on 5 of them (classification tabarena_363681, regression
tabarena_363631, 363686, 363693, 363705) and changes nothing on the other 4 (DECLARATION 17.1). All numbers in this
document are under the cap. A rerun with the cap off is in progress; its numbers are not reported here.

**Development screen.** Stage 1 used 16 tasks: the "focus 12" (regression airfoil, yacht, tabarena_363625, car,
tabarena_363686, tabarena_363693; classification tabarena_363711, 363702, 363704, 363681, 363623, 363626) and the
"guard 4" (classification digits, tabarena_363614; regression wine, abalone) (DECLARATION section 3). The other 13
tasks (classification balance, breast_cancer, iris, wine, zebra, zebra_special; regression body_fat, diabets,
energy_efficiency, student_performance, tabarena_363631, tabarena_363675, tabarena_363705) did not enter the Stage 1
screen of `be`. All 29 tasks had been used in earlier development, so even these 13 are not clean held-out tasks.

**Seeds and stages.**

- Stage 0 (probes on the `ac` core) and Stage 1 (screens of new cores) use development seeds 20 and 21, validation
  rows only. No test row enters any choice.
- Stage 2 uses evaluation seeds 50, 51 and 52 and scores on their test rows. Only arms declared beforehand were run
  there.

**Validation halves.** Each split's validation rows are cut 50/50 into half A and half B (`train_test_split`,
stratified by class when possible, `random_state = seed + 20261213`; DECLARATION section 2). In Stage 1, every unit,
the parents and the baselines included, early-stops and restores its best epoch on half A of its own seed. In Stage 2
only the arms `be_eval`, `mnca_eval`, `tabm_eval` and `catboost_eval` do so. The recorded lines `ac`, `ac` + pair RF,
`pairrf_F` and the recorded native winners (`catboost_native`, `tabm_native`, `modernnca_q`) early-stopped on all
validation rows of the evaluation seed (`stage2/summary.md`), and TabPFN v2 does not early-stop. This asymmetry applies
to the headline comparisons with `ac` (0.7008) and `ac` + pair RF (0.8658) and to the "recorded winner" column of 8.6.

**Selection rules.** Each arm has 32 configurations, the size of the `ac` grid (the "equal count" rule).

- Pick-1 cross-seed (Stage 1 default): for scoring seed \( s \), the configuration is chosen on the other development
  seed's half B (error, then loss, then declared order) and scored on seed \( s \)'s half B, both ways; both scored
  values enter the comparison as the two seeds of the task.
- Top-\( k \) (section 11): the best \( k \) by the same cross-seed ranking are averaged (regression mean value,
  classification mean class probability, then argmax).
- selA, selAB, selAB_top5, greedy (section 12): selA ranks on the scoring seed's own half A; selAB ranks by the mean
  of that rank and the other seed's half-B rank; selAB_top5 averages the best five under selAB; greedy is a Caruana
  ensemble on half A. None reads the scoring rows.
- Evaluation-time form (Stage 2, `tools/t1_sota_stage2.eval_ranking`): for each task and evaluation seed, the 32
  configurations are ranked by the mean of their rank on that seed's half A and their rank on its half B (ties by the
  half-B error, then declared order); `_top5` averages the best five test predictions and `_pick1` is the best single
  configuration. No test row and no other seed is read to rank.

**Error.** The error is 1 - accuracy for classification and the RMSE of the train-standardised target for
regression.

**GMR.** For a comparison "A vs B", the code (`tools/t1_pair_gate.compare`) computes, per task, the mean over seeds of
\( \ln((e_A + \epsilon) / (e_B + \epsilon)) \), where \( \epsilon = 0.5 / n \) for classification (\( n \) is the number
of scored rows) and \( \epsilon = 0 \) for regression, and reports the exponential of the mean over tasks. A GMR below
1 means that A has the lower error. A task whose log ratio is not finite (for example an inf cell) is left out of the
GMR and counted as a loss in W/T/L.

**W/T/L.** W/T/L counts the tasks where A wins, ties or loses on the seed-mean error. A classification tie requires
the same total count of wrong rows over the seeds; a regression tie requires an absolute difference of at most
\( 10^{-9} \).

**Exploratory.** No significance test was run. Stage 1 has 2 development seeds per task and Stage 2 has 3 evaluation
seeds. The per-task seed standard deviation is about the size of the per-task gaps (diagnosis plan, section 2.4).

**What "fair reference" means.** A fair reference is a baseline that gets exactly the protocol of the arm it is
compared with. In Stage 1, `mnca_s1` is ModernNCA-q's own 32-point grid run as new units under the Stage 1 protocol:
early stopping on half A, cross-seed choice on half B, scored on half B. The earlier reference `mnca_q` (the S0-2
refit of the recorded winner of an earlier study) was not fair: its configuration was chosen on all validation rows
of both development seeds, and it early-stopped on halves A and B together, so its scoring rows had been used both to
choose it and to stop it (section 5.3 measures the size of this). In Stage 2, "same treatment" means that CatBoost,
TabM and ModernNCA-q run their own 32-point grids on each evaluation seed, early-stop on half A, and go through
`be_eval`'s ranking and top-5 averaging code (DECLARATION section 15). TabPFN v2 has no configuration choice and stays
as recorded (8 estimators, raw columns).

---

## 3. Starting point: `ac`

### 3.1 The layers, as implemented

`ac` is family `nnknn_ac` of `model/t1/allcase_fix.py` (switches `weighting = leaky`, `loss = class_mass_floor`,
`loo = id`, `bias_penalty = plain`), built by `model.common.core.build_model` and trained by `allcase_fix.train`. The
stored cases are the \( N \) training rows in order.

*Representation.* Let \( x \in \mathbb{R}^{D_0} \) be a preprocessed row (standardised numeric columns and one-hot
columns). The representation \( \phi(x) \) is either \( x \) itself (`representation = raw`) or the output of a
two-layer MLP \( D_0 \to 32 \to 16 \) with ReLU after each layer and no dropout (`representation = mlp`,
`MLPFeatureProjector`, `mlp_dims = (32, 16)`, `mlp_dropout = 0`). Let \( D \) be the dimension of \( \phi(x) \).

*Per-case feature weights.* Let \( S \) be the number of shared weight patterns (`glocal_fw_set_num`). The model holds
a pattern matrix \( F \in \mathbb{R}^{S \times D} \) (initialised to ones when \( S = 1 \), else uniform on [0, 1])
and a per-case mixing matrix \( G \in \mathbb{R}^{N \times S} \) (initialised to \( 1/S \) in every entry). The
effective weight matrix is

\[ W = \mathrm{lrelu}(G)\, \mathrm{lrelu}(F) \in \mathbb{R}^{N \times D}, \]

where \( \mathrm{lrelu} \) is the leaky ReLU with slope 0.001 (`effective_weights`, `leaky`). Row \( W_n \) is the
feature weighting of case \( n \); its entries can be slightly negative.

*Feature distance.* For a query \( q \) and case \( n \),

\[ d_n(q) = \sqrt{\max\Big(0, \sum_{j=1}^{D} W_{nj}\, \big(\phi(q)_j - \phi(x_n)_j\big)^2\Big)} \]

(`weighted_distance`, computed elementwise, so an exact duplicate is at distance exactly 0).

*Case activation.* The score of case \( n \) is \( z_n(q) = b_n - d_n(q) \), where \( b_n \) is the learned bias of
case \( n \). The biases start at a common value, the mean over cases of the learned distance to the 5th nearest
non-self case under the initial weights (`knn_mean_bias`, `bias_init_k = 5`). The attention is

\[ w_n(q) = \frac{\exp(z_n(q)/\tau)}{\sum_{m \in E(q)} \exp(z_m(q)/\tau)}, \quad n \in E(q), \]

where \( \tau \) is a fixed temperature from the grid and \( E(q) \) is the set of eligible cases (all cases for a
validation or test query; all cases except the query's own case for a training query). The softmax runs over every
eligible case (`pre_topk_mask` false); the grid parameter `top_k` (10) is recorded but does not enter the all-case
prediction in `AllCaseFix.retrieve`.

*Label vote and read-out.* For classification the class mass is \( p_c(q) = \sum_n w_n(q)\, [y_n = c] \), renormalised
to sum 1. For regression the prediction is \( \hat y(q) = \sum_n w_n(q)\, y_n \), on the train-standardised target.
Both are convex combinations of stored labels.

*Training loss.* Regression uses the MSE of \( \hat y \). Classification uses the floored class-mass NLL
(`classification_class_mass_loss`): with \( \tilde p_c = \max(p_c, 0) + 10^{-8} \), the loss is
\( -\ln(\tilde p_y / \sum_c \tilde p_c) \). The bias penalty \( \lambda \cdot \mathrm{mean}(b^2) \) is inert because
\( \lambda \) (`lambda_case_bias`) is 0 in every T1 grid candidate.

*Leave-one-out.* In training, a batch of training rows is used as queries against all \( N \) cases, and each query's
own case is masked by its case id (`loo = id`; exact duplicates of the query under other ids stay eligible).

*Optimiser, as recorded.* Adam (`model.common.core.make_optimizer`) with three parameter groups: the per-case
parameters (biases \( b \), mixing \( G \)) at `lr_case`, the patterns \( F \) at `lr_glocal` = `lr_case`, and the
MLP (when present) at `lr_feature` = 0.1 x `lr_case` (`t1_grid_search.nnknn_core_settings`); weight decay \( 10^{-5} \)
on every group; gradient clipping at a total norm of 0.5 over all parameters; batch size 64. Early stopping uses the
validation loss with an improvement tolerance of \( 10^{-9} \); the best state is restored. In Stage 1 the budget is
300 epochs with patience 40 and the early-stopping rows are half A.

### 3.2 What `ac` can explain

Each prediction decomposes into named cases (attention \( w_n \) times label \( y_n \)). Each case's attention
decomposes into its bias \( b_n \) and its distance, and each distance decomposes into per-feature terms
\( W_{nj} (\phi(q)_j - \phi(x_n)_j)^2 \) with a weight vector that belongs to that case. With `representation = raw`,
which the recorded `ac` used on 19 of the 29 tasks (diagnosis plan, H1), these features are the input columns; with
`mlp` they are the 16 MLP outputs.

### 3.3 Where `ac` stood, and what the Stage 0 probes said

Evaluation seeds, earlier studies (diagnosis plan, sections 1 and 2.3). The `ac` core alone (retrieval only) had GMR
1.18 against CatBoost, 1.34 against TabM (native) and 1.47 against TabPFN v2. Our best pipeline then, F retrieval plus
the pair random forest (`pairrf_F`), had GMR 0.913 (10/1/18) against CatBoost (native), 1.047 (10/0/19) against TabM
(native), 1.054 (10/2/17) against ModernNCA (quantile) and 1.104 (4/3/17, 24 tasks) against TabPFN v2. ModernNCA-q
uses the same read-out rule as `ac` (a softmax-weighted label average over a distance; `ac`'s distance is per-case and
per-feature weighted, ModernNCA-q's is a plain Euclidean distance of its embeddings), so the plan
attributed that gap to representation, regularisation and candidate sampling (hypothesis H1).

Stage 0 probes (development seeds, validation rows, cross-seed selection; `results/t1/sota_gap_20261213_r760/summary.md`):

| probe | question | comparison | tasks | W/T/L | GMR (A/B) | verdict |
|---|---|---|---:|---|---:|---|
| S0-7 | the TabPFN v2 target line | `ac` + pair RF (rf4) vs TabPFN v2, all | 29 | 7/3/19 | 1.0768 | (no rule) |
| S0-7 | same, regression | rf4 vs TabPFN v2 | 15 | 3/0/12 | 1.1195 | (no rule) |
| S0-7 | same, classification | rf4 vs TabPFN v2 | 14 | 4/3/7 | 1.0329 | (no rule) |
| S0-7 | same, focus 12 | rf4 vs TabPFN v2 | 12 | 2/0/10 | 1.1627 | (no rule) |
| S0-3 | is the local-constant read-out the main cause on smooth regression (H2)? | local linear correction `ll` vs rf4, family A | 9 | 4/0/5 | 1.0540 | not the main cause |
| S0-3 | same, with the adapter | `ll_rf` vs rf4, family A | 9 | 3/0/6 | 1.0665 | not the main cause |
| S0-4 | does the pair RF bypass the cases (H6)? | error with the top-10 cases replaced at random / original error | 29 | - | 3.2274 | the cases matter |
| S0-9 | should "no adapter" be an option (H6b)? | rf5 vs rf4 | 29 | 7/18/4 | 0.9894 | keep 4 options (airfoil worse by more than one SD) |
| S0-10 | is the adapter hurt by in-sample training pairs (H6c)? | cross-fitted `cf` vs rf4 | 16 | 1/4/11 | 1.0020 | not supported |
| S0-10 | same, validation-query pairs | `va_B` vs rf4 on half B | 16 | 6/3/7 | 1.0543 | not supported |
| S0-2 | does our reuse stage help on a strong encoder? | pair RF on ModernNCA-q's retrieval vs ModernNCA-q | 15 | 7/2/6 | 1.0078 | no gain |
| S0-6 | can TabPFN v2 work from the core's retrieved cases? | TabPFN on the top-k `ac` cases vs full-context TabPFN | 29 | 14/3/12 | 0.9816 | a route exists |
| S0-11 | is early stopping on the loss the problem (H10)? | error still falls after the loss minimum on at least 2 of 3 tasks | 3 | - | - | H5 stays (only tabarena_363623 "yes") |
| S0-12 | noise floor and target skew (H11, H9) | Spearman \( \rho \) of the absolute skew vs \( \ln(e_{rf4}/e_{TabPFN}) \) | 15 | - | - | no focus task near its floor; \( \rho = 0.186 \): no target-transform arm |

Source: `results/t1/sota_gap_20261213_r760/summary.md`.

Caveat (DECLARATION section 2). Every Stage 0 core early-stopped on all validation rows of its split, the rows it is
scored on, and the base `ac` core (the `allcase_fix_20261206` winner) and the ModernNCA-q winner refitted by S0-2 were
both selected earlier on the validation rows of the same development seeds. Parent and child arms share this
contamination, so the comparisons inside the table stay fair, but the absolute errors are optimistic and not comparable
with evaluation-seed numbers or with the half-A stopping of Stage 1 and later.

Reading. The probes that changed the plan were S0-2, S0-3, S0-9 and S0-10: none of the cheap fixes to the reuse stage
or the read-out helped, and our reuse stage added nothing on top of ModernNCA's retrieval. That left the retrieval core
itself as the place to work (H1, representation capacity), with the shared-weight ensemble (H3) as the next candidate.
S0-4 showed that the pair adapter on `ac` does depend on its cases (replacing them multiplies the error by 3.2274), so
the adapter was kept as an optional reuse stage. S0-6 left a route to TabPFN open, which section 6.6 tests on `be`.

---

## 4. `wide` (Stage 1, round 1, declared 2026-12-13)

### 4.1 Motivation and hypothesis

H1 of the diagnosis plan: `ac` lacks representation capacity. It has no wide encoder, no learned numeric embedding,
and on raw inputs its metric can only weight coordinate axes. Most of its parameters are per-case parameters. The plan
estimated about 15k parameters for `ac` at \( N = 3000 \), most of them per case, against about 0.8M for ModernNCA (an
estimate, diagnosis plan H1). The hypothesis was that a learned encoder in front of the distance closes the gap to
ModernNCA, TabM and CatBoost.

### 4.2 Architecture, as implemented (`model/t1/nnknn_wide.py`, family `nnknn_wide`)

*Numeric embeddings (PLR-lite, `modernnca_baseline.PLREmbeddings`, `lite=True`).* The grid's rows hold \( m \) leading
numeric columns (standardised) followed by one-hot columns. For numeric column \( j \), the embedding is

\[ v_j = \mathrm{ReLU}\big(A\, [\cos(2\pi f_j x_j);\ \sin(2\pi f_j x_j)] + a\big) \in \mathbb{R}^{d_e}, \]

where \( f_j \in \mathbb{R}^{K_f} \) is the column's trainable frequency vector (initialised from
\( \mathcal{N}(0, \sigma^2) \), where \( \sigma \) is `frequency_scale` and \( K_f \) is `n_frequencies`), and \( A \in
\mathbb{R}^{d_e \times 2K_f} \) and \( a \) are one linear layer shared by all numeric columns ("lite"), where \( d_e \)
is `d_embedding`.

*Categorical handling.* The one-hot columns are not embedded; they are concatenated unchanged after the numeric
embeddings.

*Encoder.* With \( u = [v_1; \dots; v_m; x_{\text{one-hot}}] \),

\[ e(x) = \mathrm{BN}\big(B_L \circ \dots \circ B_1(\mathrm{Lin}(u))\big), \quad B_\ell(h) = \mathrm{Dropout}(\mathrm{ReLU}(\mathrm{Lin}_{dim \to dim}(\mathrm{BN}(h)))), \]

where `dim` is the embedding width, \( L \) = `n_blocks`, and the final BatchNorm is always present.

*Distance and attention.* \( d_i(q) = \lVert e(q) - e(x_i) \rVert_2 \) from one matrix product,
\( \sqrt{\max(\lVert e(q) \rVert^2 + \lVert e(x_i) \rVert^2 - 2 e(q)^\top e(x_i),\ 10^{-12})} \). The score is
\( z_i = b_i - d_i \), where \( b_i \) is a per-case bias when `case_bias` is on (initialised to 0) and 0 otherwise. The
attention is \( w = \mathrm{softmax}(z / \tau) \) over the eligible cases, where \( \tau \) is fixed or learned on a
log scale (`learn_tau`). The read-out is the label vote of section 3.1.

*Candidates in training.* Each training batch (`batch_size` rows) is compared with all \( N \) cases
(`sample_rate` = 1) or with a uniform sample of \( \max(2, \mathrm{round}(r N)) \) cases drawn anew per batch. Queries
and candidates go through the encoder in one joint pass (one train-mode BatchNorm pass over both). The query's own
case is masked by case id when it is in the candidate set.

*Loss.* Classification: \( -\ln \sum_{i \text{ eligible},\, y_i = y} w_i \), computed in log space; a query without an
eligible case of its class carries no gradient and is counted. Regression: MSE.

*Optimiser.* AdamW with the encoder at `lr` and `weight_decay`, the biases at `lr_bias` without decay, and the log
temperature at `lr` without decay. Early stopping on the validation loss or the validation error (`stop_metric`); the
best state is restored.

### 4.3 What is kept from NN-kNN and what is replaced

Kept: the stored cases are the training rows; each case has an optional bias; attention is a temperature softmax of
bias minus distance over all eligible cases; leave-one-out by case id; the prediction is a label vote. Replaced: the
per-feature distance in input space and the per-case feature weights \( W \) are gone. There is one shared metric: a
Euclidean distance in a learned embedding. The declaration names the final BatchNorm's affine scale as a learned global
diagonal weight of that embedding (DECLARATION 9.2). The bias is a searched option rather than always on.

### 4.4 Search space (32 random draws, generator seed 2026121311; `tools/t1_sota_stage1._wide_draw`)

PLR on; `n_frequencies` integer uniform [16, 96]; `frequency_scale` log-uniform [0.01, 10]; `d_embedding` integer
uniform [16, 32]; `dim` {128, 256, 512}; `n_blocks` {0, 1, 2}; `dropout` uniform [0, 0.5]; `lr` log-uniform
[1e-4, 1e-2]; `weight_decay` log-uniform [1e-6, 1e-3]; \( \tau \) log-uniform [0.1, 4]; `learn_tau` {off, on};
`case_bias` {off, on}; `lr_bias` log-uniform [1e-3, 1e-1] when the bias is on; `sample_rate` 1.0 with probability 0.25,
else uniform [0.05, 0.6]; `batch_size` {128, 256, 512}; `stop_metric` {loss, error}. The plan asked for 48 draws; 32
were drawn to match the 32-point `ac` grid.

### 4.5 The factorial design (`wide_fact`)

Three factors, two levels each: PLR {off, on} x width `dim` {32, 256} x (AdamW weight decay plus dropout) {off: both 0,
on: the drawn values}. Eight base configurations were drawn once from the main space (with `n_blocks` {1, 2}, so that
dropout acts; generator seed 2026121312), and each of the 8 cells applies its fixed factor levels to the same 8 draws
(paired cells). Each factor level is the union of its 4 cells, 32 configurations per level, selected cross-seed like
any arm. Rule: a factor is a component of H1 when "on vs off" has GMR at most 0.97.

| factor (on vs off) | tasks | W/T/L | GMR (A/B) | verdict |
|---|---:|---|---:|---|
| PLR on vs off | 16 | 8/1/7 | 0.8578 | component |
| width 256 vs 32 | 16 | 12/1/3 | 0.8695 | component |
| weight decay + dropout on vs off | 16 | 6/0/10 | 1.0357 | not shown |

Source: `stage1/summary.md`.

### 4.6 Results

| A | vs B | tasks | W/T/L | GMR (A/B) | rule | verdict |
|---|---|---:|---|---:|---|---|
| `wide` | `ac` (retrieval only) | 16 | 11/1/4 | 0.8942 | reference | - |
| `wide_rf` | `ac_rf` (both + pair RF) | 16 | 9/1/6 | 0.9260 | S1-1 (a): at most 0.95 | keep |
| `wide` | `mnca_q` (leaky reference) | 15 | 0/0/15 | 1.1975 | reference | - |
| `wide_rf` | `mnca_q` (leaky reference) | 15 | 1/1/13 | 1.1124 | S1-1 (b): at most 1.00 | drop |
| `wide` | `mnca_s1` (fair reference, added in round 2) | 15 | 7/0/8 | 1.0300 | reference | - |
| `wide_rf` | `mnca_s1` (fair reference, added in round 2) | 15 | 7/0/8 | 0.9568 | S1-1 (b) twin: at most 1.00 | keep |

Source: `stage1/summary.md`.

On the development seeds, `wide` has lower error than `ac` (GMR 0.8942). PLR and width are the factors that mattered
inside the `wide` space; weight decay plus dropout did not. Against the leaky reference `wide` lost every task, which
first read as "another, weaker ModernNCA". Against the fair reference it is slightly behind, at the edge of level (GMR
1.0300, 7/0/8; the Stage 2 orientation threshold reads at least 1.02 as behind).

### 4.7 What was found wrong or mis-aligned in `wide`

After the round-1 screen had been read (`wide` vs `mnca_q`: 0/0/15, GMR 1.1975), a code reading compared `wide` with
the repository's ModernNCA-q and found no hard bug, but eight differences (DECLARATION 10.1):

1. Protocol. `mnca_q` was chosen on all validation rows of both development seeds and early-stopped on halves A and B;
   `wide` early-stopped on half A and was chosen on the other seed's half B. This favours `mnca_q`; the gap was largest
   on the tasks with the fewest scoring rows (yacht, tabarena_363625, 363626, 363614).
2. Inputs. ModernNCA-q quantile-transforms the numeric columns to a normal distribution (fitted on the training rows
   with noise); `wide` used standardised inputs. Measured: 11 of the 32 `wide` draws have \( \sigma > 1 \)
   (`configs/t1/sota_gap_20261213/stage1/wide.json`). Hypothesis from the code reading (the declaration's assertion,
   not measured): on standardised inputs such frequencies give near-random codes.
3. Encoder. ModernNCA's block is BN, Linear(dim, d_block), ReLU, Dropout, Linear(d_block, dim); `wide`'s block is BN,
   Linear(dim, dim), ReLU, Dropout. ModernNCA has a final BatchNorm only when `n_blocks` > 0; `wide` always has one.
4. Training step. ModernNCA uses \( \max(2, \lceil N/1024 \rceil) \) batches per epoch, and as candidates the batch
   itself plus \( \lfloor r (N - B) \rfloor \) other rows (at least about half of the cases; about 65% when
   \( N \le 2048 \), where there are 2 batches, with the grid's lower `sample_rate` 0.3; on a 3,000-row task, 3 batches
   of 1,000 rows and \( r = 0.3 \) give 1,600 candidates, 53%; `nnknn_wide2` docstring, `mnca_batches`, `mnca_extra`;
   DECLARATION 10.1 says "at least about 65%", which the code does not support for \( N > 2048 \)); `wide` used a
   uniform share \( r \in [0.05, 0.6] \) of the cases in 75% of its draws, batches of 128-512 rows, and one joint
   BatchNorm pass over queries and candidates (ModernNCA uses two passes).
5. Search space. 27 of the 32 chosen `wide` configurations had \( \tau \ge 1 \) (three near the upper edge 4), while
   the draw put about 62% of its mass below 1; 5 of 32 draws had `lr` < 3e-4
   (`configs/t1/sota_gap_20261213/stage1/wide.json`; the declaration's figure of about 10 does not match the
   configuration file), with only 1-4 steps per epoch; `d_embedding` was capped at 32 (ModernNCA-q uses 34).
6. Per-case biases under AdamW moved every case at every step through Adam momentum, including cases that were not
   sampled.
7. `stop_metric = error` duplicates `loss` for regression and is coarse on small half-A sets for classification.
8. Classification loss. ModernNCA uses \( \mathrm{nll}(\ln(\text{mixture} + 10^{-7})) \), where every query counts;
   `wide` used the exact \( -\ln \sum \) over eligible same-class cases, which skips a query without such a case.

---

## 5. `wide2` (Stage 1, round 2, declared 2026-12-13)

### 5.1 The corrections, one by one (`model/t1/nnknn_wide2.py`, family `nnknn_wide2`)

Every difference found in section 4.7 became a switch. The first value of each switch is ModernNCA-q's choice and is
the default (`MNCA_EQUIVALENT`).

| switch | values (first = ModernNCA-q's choice) | what it fixes (item of 4.7) | why |
|---|---|---|---|
| `input` | `quantile` (`native_baselines.QuantileNumeric`, same fit and seed as ModernNCA-q, tables stored in the model) / `standard` | 2 | hypothesis from the code reading: PLR on quantile-normal inputs avoids near-random codes for high frequencies (untested; the corrected space also narrowed `frequency_scale` to [0.01, 0.2], so the two changes are not separated) |
| `block`, `d_block` | `mnca` (vendored `MLP_Block`: BN, Linear(dim, d_block), ReLU, Dropout, Linear(d_block, dim)) / `plain` | 3 | ModernNCA's bottleneck block |
| `final_norm` | `mnca` (final BN only when `n_blocks` > 0) / `always` | 3 | ModernNCA's encoder ends without BN when it has no blocks |
| `sampling` | `mnca` (\( \max(2, \lceil N/1024 \rceil) \) near-equal batches; candidates = the batch, own case masked, plus \( \lfloor r(N - B) \rfloor \) uniform rows outside it) / `uniform` | 4 | ModernNCA's candidate sets are larger and include the batch |
| `encode` | `separate` (queries and extra candidates in two train-mode BN passes) / `joint` | 4 | ModernNCA's two passes |
| `cls_loss` | `mnca` (\( -\ln(p_y + 10^{-7}) \), every query counts) / `exact` | 8 | ModernNCA's loss |
| `case_bias`, `lr_bias` | off / on with a lazy Adam step that updates only the step's candidate cases, no decay (`LazyBiasAdam`) | 6 | no momentum drift of cases that were not sampled |
| `learn_tau` | off / on | - | ModernNCA's temperature is fixed |
| `stop_metric` | `loss` / `error` | 7 | the error criterion was redundant or coarse |

The prediction is unchanged in kind: \( \hat y(q) = \sum_i w_i y_i \) with \( w = \mathrm{softmax}((b - d)/\tau) \) over
the stored cases, own case excluded for training queries, where \( d \) is the Euclidean distance of the encoder
outputs. One
AdamW group covers the encoder (`lr`, `weight_decay`), as in ModernNCA; AdamW's decay also acts on the BatchNorm and
Linear biases, as in ModernNCA. With `n_blocks` = 0 and `final_norm` = `mnca` there is no BatchNorm at all, so in those
configurations there is no learned diagonal weight on the embedding.

Corrected search space (32 random draws, generator seed 2026121321; `tools/t1_sota_stage1._wide2_draw`): `input`
quantile; PLR on with `n_frequencies` integer uniform [48, 96], `frequency_scale` log-uniform [0.01, 0.2], `d_embedding`
integer uniform [16, 64]; `dim` {128, 256, 512}; `n_blocks` {0, 1, 2}; `block` mnca with `d_block` {256, 512, 1024};
`final_norm` mnca; `dropout` uniform [0, 0.4]; `lr` log-uniform [3e-4, 1e-2]; `weight_decay` log-uniform [1e-5, 1e-3];
\( \tau = 1 \) with probability 1/2, else log-uniform [0.5, 8]; `learn_tau` off; `case_bias` on with probability 1/4
(`lr_bias` log-uniform [1e-4, 1e-2]); `sampling` mnca with `sample_rate` uniform [0.2, 0.8]; `encode` separate;
`cls_loss` mnca; `stop_metric` loss.

### 5.2 The parity design

"Aligned with ModernNCA" means: with `parity_params` (every switch at its first value, no bias, \( \tau \) equal to
ModernNCA's temperature T) and with weights copied from a ModernNCA-q network (`copy_from_modernnca`), `nnknn_wide2`
gives ModernNCA-q's prediction, its training-step loss, its encoder gradient and its BatchNorm running statistics on a
small fixture (the declaration records a test at tolerance \( 10^{-4} \); this document did not rerun it). Whole
training trajectories are not compared: the two codes draw batches and candidates from different random streams, build
parameters in a different order, and compute the distance in a different (algebraically equal) form.

The parity arm `wide2_par` runs `nnknn_wide2` with the `parity_params` of each task's recorded ModernNCA-q winner (one
configuration per task, no choice). Its reference `mnca_s1_w` is `mnca_s1`'s unit of the same grid point under the
same protocol (no choice either). The rule: GMR within [0.97, 1.03] means the implementations are at parity.

### 5.3 The leaky-reference finding

`mnca_q` had been selected on all validation rows of both development seeds (halves A and B, both seeds) in an earlier
study, and refitted with early stopping on halves A and B. The Stage 1 scoring rows are half B, so `mnca_q` had seen its
scoring rows twice: once to stop and restore its best epoch and once to be chosen. Three reference rows measure this:

| A | vs B | what differs | tasks | W/T/L | GMR (A/B) |
|---|---|---|---:|---|---:|
| `mnca_q` | `mnca_s1_w` | early stopping on A + B vs on A (same configuration) | 15 | 12/3/0 | 0.8830 |
| `mnca_s1_w` | `mnca_s1` | configuration picked on the scoring rows vs cross-seed choice | 15 | 10/1/4 | 0.9741 |
| `mnca_q` | `mnca_s1` | both together | 15 | 14/0/1 | 0.8601 |

Source: `stage1/summary.md`.

The leaky reference had about 14% lower error than the fair one (GMR 0.8601). Most of that came from early stopping on
the scoring rows (0.8830), less from selection on them (0.9741). One caveat (hypothesis, not tested): stopping on A + B
also uses twice as many stopping rows, so part of the 0.8830 may come from a less noisy stopping signal rather than
from the leak itself. The finding changed the reading of round 1: `wide` vs `mnca_q` 1.1975 became `wide` vs `mnca_s1`
1.0300, and S1-1 rule (b) for `wide_rf` turned from "drop" (1.1124) into "keep" (0.9568).

The same leak shows in the oracle rows (diagnosis 5a): the best of 32 configurations on a seed's own half B, which is as
leaky as `mnca_q`, gives `wide_oracle` vs `mnca_q` 0.9966 (6/1/8), `wide2_oracle` vs `mnca_q` 0.9205 (10/3/2),
`be_oracle` vs `mnca_q` 0.8719 (14/1/0) and `mnca_s1_oracle` vs `mnca_q` 0.9929 (10/2/3) (`stage1/summary.md`).

### 5.4 Results

| A | vs B | tasks | W/T/L | GMR (A/B) | rule | verdict |
|---|---|---:|---|---:|---|---|
| `wide2_par` | `mnca_s1_w` | 15 | 5/1/9 | 1.0033 | parity: 0.97 to 1.03 | parity |
| `wide2_par` | `mnca_s1` | 15 | 10/2/3 | 0.9773 | reference (contains the selection leak) | - |
| `wide2` | `wide` | 16 | 6/0/10 | 0.9656 | reference | - |
| `wide2` | `mnca_s1` | 15 | 7/1/7 | 0.9832 | reference | - |
| `wide2` | `mnca_q` (leaky) | 15 | 2/1/12 | 1.1432 | reference | - |
| `wide2` | TabPFN v2 (`tabpfn8_B`) | 16 | 2/2/12 | 1.2095 | reference | - |
| `wide2_rf` | `ac_rf` | 16 | 8/2/6 | 0.9425 | (a): at most 0.95 | keep |
| `wide2_rf` | `mnca_s1` | 15 | 7/1/7 | 0.9611 | (b): at most 1.00 | keep |
| `wide2_rf` | `wide2` | 16 | 4/3/9 | 0.9788 | reference | - |

Source: `stage1/summary.md`.

The parity arm is inside the band (1.0033), so the corrected implementation behaves like ModernNCA-q under one
protocol. The declaration asks that the band be read against ModernNCA's own seed-to-seed spread; that spread was not
computed here (it can be read from `stage1/screen_spread.csv`, which holds the per-seed pick errors of `mnca_s1` on both
development seeds). `wide2` is level with the fair ModernNCA reference (0.9832, 7/1/7). Against `wide` the
corrections give GMR 0.9656 but only 6 of 16 task wins, so the step from `wide` to `wide2` is a small and mixed
improvement in error; its main value was to make the comparison with ModernNCA interpretable.

### 5.5 Selection noise (sections 11 and 12)

The oracle rows show that the 32 configurations contain good ones, while the cross-seed pick loses much of that. For
`wide2`, the best of 32 on the scoring seed's own half B has GMR 0.9205 against `mnca_q`, while the cross-seed pick has
1.1432. The median rank of the cross-seed pick on the scoring seed's half B is 6.0 for `wide`, 11.5 for `wide2`, 8.0 for
`be` and 8.0 for `mnca_s1` (32, 32, 32 and 30 task-seed cells; counted from `stage1/screen_spread.csv`). Two remedies
were declared before their numbers were computed:

| A | vs B | tasks | W/T/L | GMR (A/B) | rule | verdict |
|---|---|---:|---|---:|---|---|
| `wide_top5` | `wide` | 16 | 14/0/2 | 0.9150 | top-5 kept if at most 0.98 | keep k=5 |
| `wide2_top5` | `wide2` | 16 | 13/0/3 | 0.9552 | same | keep k=5 |
| `be_top5` | `be` | 16 | 10/1/5 | 0.9823 | same | drop |
| `mnca_s1_top5` | `mnca_s1` | 15 | 11/2/2 | 0.9590 | same | keep k=5 |
| `wide2_selAB_top5` | `wide2` | 16 | 12/0/4 | 0.9434 | section 12: lowest GMR among the candidate rules, if at most 0.97 and its ModernNCA guard at most 1.00 | selAB_top5 |
| `mnca_s1_selAB_top5` | `mnca_s1` | 15 | 12/1/2 | 0.9648 | guard of the section 12 rule | (passes) |
| `be_selAB_top5` | `be` | 16 | 11/2/3 | 0.9707 | reference | - |

Source: `stage1/summary.md`.

Note on the procedure. Section 11's own rule dropped top-5 averaging for `be` (0.9823 is above 0.98). Section 12's rule
was decided on `wide2` (with the `mnca_s1` guard) and chose selAB_top5 "for later rounds". Section 14 then applied the
evaluation-time form of selAB_top5 to `be`. The declared order of the rules allows this, but the two rules give
different answers for `be`; on the development seeds `be_selAB_top5` vs `be` is 0.9707 (11/2/3).

---

## 6. `be` (Stage 1, round 2, declared 2026-12-13)

### 6.1 Principle, as implemented (family `nnknn_be`, `WideCBR2` with `members` = k)

`be` is `wide2` with a TabM-mini style shared-weight ensemble inside the encoder.

*Plan and implementation differ.* The diagnosis plan's S1-2 (`../reports/2026-12-13-nnknn-vs-sota-diagnosis.md`,
section 4.2) described a BatchEnsemble in which each member has its own rank-1 adapter, its own feature-weight vector
and its own temperature, with \( k \in \{8, 16, 32\} \), a \( k = 8 \) pilot on 6 focus tasks before a full run, and an
explanation as the union of the members' top cases. The code (`nnknn_wide2.Encoder2`, `_adapter_signs`) and DECLARATION
10.3 have one multiplicative sign-initialised adapter per member on the encoder input, a shared temperature, shared
biases and \( k \in \{8, 16\} \); no pilot was run, and the retrieval output is the mean attention. This document follows
the code.

*What is per member.* Member \( j \in \{1, \dots, k\} \) owns one trainable vector \( r_j \in \mathbb{R}^{P} \), where
\( P \) is the width of the encoder input after the PLR embeddings. It multiplies the input elementwise:
\( u^{(j)} = r_j \odot u \).

*What is shared.* The quantile transform, the PLR embeddings, the first Linear layer, all MLP blocks, the final
BatchNorm, the per-case biases (when on) and the temperature are shared by all members. BatchNorm sees the \( k \)
members' rows as one batch. All members use the same training batch and the same candidate set at each step.

*How members are made different.* \( r_j \) is initialised with random signs, one sign per source column: all
\( d_e \) entries of a numeric column's embedding get the same sign, and each one-hot column gets its own sign
(`_adapter_signs`). The members' sign rows are drawn without replacement, so they are distinct whenever the
\( 2^{c} \) patterns of the \( c \) source columns allow it; with \( 2^c < k \) repeats are unavoidable. After
initialisation \( r_j \) is trained (in the encoder's AdamW group, with its weight decay).

*Member attention and prediction.* Let \( h^{(j)}(x) \) denote the encoder output for member \( j \). Then

\[ d^{(j)}_i(q) = \lVert h^{(j)}(q) - h^{(j)}(x_i) \rVert_2, \qquad w^{(j)}(q) = \mathrm{softmax}\big((b - d^{(j)}(q))/\tau\big), \]

and member \( j \)'s prediction is \( w^{(j)\top} Y \), where \( Y \) holds the stored labels (one-hot rows or values).

*Combination.* The model's prediction is the mean of the member predictions,

\[ \hat y(q) = \frac{1}{k} \sum_{j=1}^{k} w^{(j)}(q)^\top Y = \bar w(q)^\top Y, \qquad \bar w(q) = \frac{1}{k} \sum_j w^{(j)}(q), \]

which is still a convex combination of stored labels. For classification this is the mean class mass.

*Training loss.* The loss is the mean over members of each member's loss on the same batch and candidates (MSE, or
\( -\ln(p^{(j)}_y + 10^{-7}) \) for classification), not the loss of the averaged prediction.

*Member count.* \( k = 8 \) for even configuration index \( j \) and \( k = 16 \) for odd \( j \); configuration \( j \)
of `be` is configuration \( j \) of `wide2` plus `members` (paired comparison). Of the 32 `be` configurations, 16 have
8 members and 16 have 16; 10 have the per-case bias on (counted from `configs/t1/sota_gap_20261213/stage1/be.json`).

*What the mean attention means for explanation.* \( \bar w \) is an exact decomposition of the prediction into named
cases: \( \hat y = \sum_i \bar w_i y_i \). It is not the softmax of any single distance: each member measures distance
in its own embedding (the shared network applied to a differently scaled input). The retrieval interface reports
`scores` = \( \tau \ln \bar w \) so that a softmax of the scores returns \( \bar w \); this is a constructed quantity,
not a bias-minus-distance score. The deletion tools renormalise \( \bar w \) over the remaining cases, which for
\( k > 1 \) approximates renormalising each member (declared). For the top-5 line, the prediction is the mean over 5
configurations of their mean attentions times the labels, so the explanation is a mean of 5 x (8 or 16) attention
vectors.

### 6.2 Cost

Extra parameters: \( k \cdot P \) adapter entries. Compute: every encoder pass processes \( k \) times as many rows,
and the attention matrices are \( k \) times larger. Measured on tabarena_363681 (3,000 training rows, 120 input
columns), seed 20, 3 configurations, 5 epochs (`stage1/timing.csv`):

| arm | seconds per epoch (3 configurations) | first-epoch seconds (3 configurations) | peak GPU memory (GB) |
|---|---|---|---|
| `acd` (the `ac` code with the duplicate-excluding LOO switch; one CPU thread) | 11.13, 10.98, 10.96 | - (not recorded) | - (CPU) |
| `mnca_s1` (one CPU thread) | 0.356, 0.165, 0.117 | - (not recorded) | - (CPU) |
| `wide` (GPU) | 1.287, 0.159, 0.067 | 5.67, 0.11, 0.08 | 0.07, 0.07, 0.08 |
| `wide2` (GPU) | 1.246, 0.087, 0.059 | 6.01, 0.26, 0.10 | 0.12, 0.11, 0.11 |
| `be` (GPU) | 0.860, 0.082, 0.055 | 4.06, 0.24, 0.07 | 0.90, 1.32, 1.34 |
| `bea` (GPU) | 0.420, 0.071, 0.077 | 1.94, 0.12, 0.08 | 1.20, 1.58, 1.56 |

Source: `stage1/timing.csv` (also `stage1/summary.md`). The timed configurations differ between arms, so the rows are
not paired; `ac` itself was not timed. The spread between the three configurations of one arm is large (for
`be`, 0.055 to 0.860 s per epoch). In every GPU arm the first timed configuration has a much slower first epoch (1.94 to
6.01 s, against 0.07 to 0.26 s for the other configurations), so that configuration carries the GPU warm-up and its
seconds per epoch (an average over 5 epochs that includes the first) are inflated; the per-epoch figures of the second
and third configurations are the better guide. The whole `be` screen (16 tasks x 2 seeds x 32 configurations) took
about 2 GPU-hours (DECLARATION section 14).

### 6.3 Why an ensemble should help a neighbour model (hypotheses, not tested separately)

- H-a (variance of the learned metric). A single learned embedding is one draw of a noisy fit; averaging the attention
  of several embeddings reduces the variance of the weights each case receives.
- H-b (selection noise). The pick-1 choice is noisy (section 5.5); an internal ensemble may make each configuration's
  result less sensitive to which configuration is picked.
- H-c (smoother attention). The mean of several softmaxes can spread weight over more cases than one sharp softmax,
  which acts like a larger effective neighbourhood.

One measured fact is consistent with H-b, without testing it: top-5 averaging of configurations helped `wide2`
(0.9552) and `mnca_s1` (0.9590) more than `be` (0.9823). No effective-neighbour count of `be` was recorded, so H-c was
not checked.

### 6.4 Results (development seeds)

| A | vs B | tasks | W/T/L | GMR (A/B) | rule | verdict |
|---|---|---:|---|---:|---|---|
| `be` | `wide2` (paired configurations) | 16 | 12/2/2 | 0.8686 | at most 0.98 | keep |
| `be` | `mnca_s1` | 15 | 13/0/2 | 0.8743 | reference | - |
| `be` | TabPFN v2 (`tabpfn8_B`) | 16 | 6/2/8 | 1.0506 | reference | - |
| `be_top5` | `mnca_s1_top5` (same treatment) | 15 | 12/0/3 | 0.8917 | reference | - |
| `be_selAB_top5` | `mnca_s1_selAB_top5` (same treatment) | 15 | 13/1/1 | 0.8728 | reference | - |
| `be_top5` | TabPFN v2 | 16 | 6/2/8 | 1.0319 | reference | - |
| `be_selAB_top5` | TabPFN v2 | 16 | 7/3/6 | 1.0198 | reference | - |
| `be_rf` | `ac_rf` | 16 | 13/1/2 | 0.8638 | (a): at most 0.95 | keep |
| `be_rf` | `mnca_s1` | 15 | 13/0/2 | 0.9050 | (b): at most 1.00 | keep |

Source: `stage1/summary.md`.

### 6.5 The reuse stage on top of each core

The pair random-forest adapter (Heuzi's local pair forest; `allcase_pair_adapter.py`, `pairwise_training.fit_forest`)
works on the core's frozen retrieval. It keeps each query's \( K = 10 \) heaviest cases. A forest (leaf size 5 or 20)
is trained on retrieved pairs (each training row as a query with its top-\( K \) leave-one-out cases,
`alternative_adaptation.retrieved_pairs`, weighted by the retrieval weight), described by \( [a, b, a - b] \), where
\( a \) and \( b \) are the core's standardised representations of the query and the case (for `be` the member-mean
embeddings). The forest is fitted on both orders of each pair (`pairwise_training.fit_forest`); the target is the label
difference \( y_a - y_b \) for regression (negated for the reversed order) or "same class" for classification. The
corrected contribution of each of the \( K \) cases replaces its label, either as a residual on top of the all-case
prediction (`res`) or renormalised over the top \( K \) (`ren`). The 4 options (leaf x mode) are chosen cross-seed.

| A | vs B | tasks | W/T/L | GMR (A/B) |
|---|---|---:|---|---:|
| `ac_rf` | `ac` | 16 | 10/2/4 | 0.8967 |
| `wide_rf` | `wide` | 16 | 9/1/6 | 0.9286 |
| `wide2_rf` | `wide2` | 16 | 4/3/9 | 0.9788 |
| `be_rf` | `be` | 16 | 6/2/8 | 1.0329 |
| `mnca_pairrf` (S0-2) | `mnca_q` | 15 | 7/2/6 | 1.0078 |

Source: `stage1/summary.md`; last row `summary.md` (Stage 0).

Measured: the adapter's gain shrinks as the core gets stronger, and on `be` it slightly hurts. On ModernNCA-q's
retrieval it also gave nothing. Hypotheses (not tested): (i) a stronger core leaves less residual structure that a
forest on \( [a, b, a - b] \) can find with 10 cases per query; (ii) for `be` the forest reads the member-mean
embedding, which is not the space any member measures distance in; (iii) the top-10 cases may hold a different share of
the attention under the new cores (the share was not summarised; not recorded). The S0-4 bypass test was run on `ac`
only; it was not repeated on the new cores.

### 6.6 TabPFN v2 on `be`'s retrieved cases (round 3, `be_pfn`, declared 2026-12-13)

For each scoring query, TabPFN v2 (8 estimators, raw columns) was fitted on the top-\( k \) training rows by `be`'s mean
attention (the recorded `be` pick, not retrained), \( k \in \{32, 128, 512\} \) chosen cross-seed, on at most 500
half-B rows per split (the cap binds on 10 of 32 task-seed cells). Rule (a): `be_pfn` vs TabPFN v2 on the same rows,
at most 0.98 keeps the route, at least 1.02 drops it.

| A | vs B | tasks | W/T/L | GMR (A/B) | verdict |
|---|---|---:|---|---:|---|
| `be_pfn` | TabPFN v2 on the same rows | 16 | 6/1/9 | 1.0395 | drop route |
| `be_pfn` | `be` on the same rows | 16 | 9/1/6 | 0.9962 | - |
| `be_pfn_mix` (mean of `be` and `be_pfn`) | `be_pfn` | 16 | 8/3/5 | 0.9750 | rule (b): mix over `be_pfn` |
| `be_pfn_mix` | TabPFN v2 on the same rows | 16 | 8/1/7 | 1.0136 | - |

Source: `stage1/summary.md`.

The hybrid was dropped by rule (a). It would also have made TabPFN v2 the reuse stage, so any result would have been a
statement about the hybrid, not about NN-kNN (rule (c)). On `ac`, S0-6 had found the route open (0.9816 on 29 tasks);
on `be` it is closed. The difference in task set (29 vs 16) and in reference rows is one possible reason (not tested).

---

## 7. `bea` (Stage 1, round 6, declared 2026-12-14)

### 7.1 Hypothesis

After round 4 (section 8), `be` was behind TabPFN v2 on regression, worst on small regression tasks with smooth targets
(yacht 1.44, body_fat 1.13, airfoil 1.11, energy_efficiency 1.08 in the round-4 per-task ratios, DECLARATION section
16). The declaration's hypothesis: a weighted mean of stored labels cannot move a prediction off the range of its
neighbours' labels, which biases it on smooth targets and near class boundaries; an adaptation term trained jointly
with the retrieval can correct each case's label towards the query. Section 16 calls this hypothesis H7; in the
diagnosis plan, H7 is the tuning-budget hypothesis and the closest plan hypothesis is H2 (local-constant read-out).
This document calls it the label-range hypothesis.

### 7.2 Formulas, as implemented (`AdaptiveCBR` in `model/t1/nnknn_wide2.py`, family `nnknn_bea`)

For query \( q \), member \( j \) and case \( i \), let \( h_q \) and \( h_i \) be member \( j \)'s encoder outputs (the
vectors `be` measures distance on). The adaptation network is

\[ \delta_\theta(q, i) = W_2\, \mathrm{Dropout}\big(\mathrm{ReLU}(W_1 [h_q - h_i;\ h_q;\ h_i] + b_1)\big) + b_2, \]

a one-hidden-layer MLP shared by all cases and all members (members differ only through their \( h \)). Its hidden
width is \( H = \mathrm{round}(0.125 \cdot d_{block}) \) (32, 64 or 128), its dropout is the configuration's block
dropout, and it trains in the encoder's AdamW group. The code computes the first layer as a query part plus a case part,
\( (W_d + W_q) h_q + (W_c - W_d) h_i \), which equals \( W_1 [h_q - h_i; h_q; h_i] \).

Member \( j \)'s prediction is \( \sum_i w^{(j)}_i c_{ji} \) with

- regression: \( c_{ji} = y_i + \delta_\theta(q, i) \) (train-standardised target), so
  \( \hat y = \frac1k \sum_j \sum_i w^{(j)}_i (y_i + \delta_\theta(q, i)) \);
- classification: \( c_{ji} = \mathrm{softmax}(a \cdot \mathrm{onehot}(y_i) + \delta_\theta(q, i)) \), with
  \( \delta_\theta \in \mathbb{R}^C \) and \( a = -\ln(10^{-7}) \approx 16.118 \).

The model's prediction is the mean over members, as in `be`; the loss is `be`'s loss on these mixtures.

*Top-256.* \( \delta \) is computed only for each member's 256 cases with the largest attention (training: among the
step's candidates; inference: among all cases); the remaining attention mass contributes with \( \delta = 0 \). With at
most 256 candidates, every candidate is adapted.

*Zero-initialised start.* \( W_2 = 0 \) and \( b_2 = 0 \) at initialisation, so \( \delta = 0 \) at step 0 and `bea`
starts from `be`'s prediction and loss with the same seed (declared as tested).

*Why the classification form is nearly inert.* At \( \delta = 0 \), each contribution puts
\( e^{-a}/(1 + (C - 1) e^{-a}) \le 10^{-7} \) on each other class, so the contribution is numerically `be`'s one-hot
vote. To change a vote, \( \delta \) must grow to the order of \( a \approx 16 \), while the saturated softmax gives
\( \delta \) almost no gradient. The declaration recorded, on a synthetic 3-class fixture, a largest probability change
of about \( 2 \cdot 10^{-7} \) after 100 epochs and 0.03 after 300.

### 7.3 Results and verdict

| A | vs B | scope | tasks | W/T/L | GMR (A/B) | rule | verdict |
|---|---|---|---:|---|---:|---|---|
| `bea` | `be` | all | 16 | 9/3/4 | 1.0298 | at most 0.98: keep | not supported |
| `bea` | `be` | regression (pre-stated secondary) | 8 | 5/0/3 | 1.0719 | at most 0.98 | not shown |
| `bea` | `be` | classification (reference) | 8 | 4/3/1 | 0.9893 | - | - |
| `bea` | `mnca_s1` | all | 15 | 13/0/2 | 0.9051 | - | - |
| `bea` | TabPFN v2 | all | 16 | 6/1/9 | 1.0818 | - | - |
| `bea_top5` | `be_top5` | all | 16 | 9/4/3 | 0.9815 | - | - |
| `bea_top5` | `be_top5` | regression | 8 | 6/0/2 | 0.9786 | - | - |
| `bea_top5` | TabPFN v2 | regression | 8 | 4/0/4 | 0.9736 | - | - |
| `bea_selAB_top5` | `be_selAB_top5` | all | 16 | 7/2/7 | 0.9961 | - | - |
| `bea_selAB_top5` | `be_selAB_top5` | regression | 8 | 4/0/4 | 1.0063 | - | - |

Source: `stage1/summary.md`.

`bea` did not pass its rule and was not carried to the evaluation seeds.

### 7.4 Per-task behaviour (2-seed mean scoring-row error, pick-1)

| task | `be` | `bea` | `bea` / `be` |
|---|---:|---:|---:|
| regression abalone | 0.7107 | 0.6984 | 0.983 |
| regression airfoil | 0.2146 | 0.2015 | 0.939 |
| regression car | 0.1376 | 0.1799 | 1.308 |
| regression tabarena_363625 | 0.2510 | 0.2653 | 1.057 |
| regression tabarena_363686 | 0.3184 | 0.3180 | 0.999 |
| regression tabarena_363693 | 0.6729 | 0.6617 | 0.983 |
| regression wine | 0.6918 | 0.6868 | 0.993 |
| regression yacht | 0.0468 | 0.0639 | 1.366 |
| classification digits | 0.0111 | 0.0111 | 1.000 |
| classification tabarena_363614 | 0.0000 | 0.0000 | - |
| classification tabarena_363623 | 0.0336 | 0.0324 | 0.964 |
| classification tabarena_363626 | 0.2619 | 0.2738 | 1.045 |
| classification tabarena_363681 | 0.2867 | 0.2819 | 0.983 |
| classification tabarena_363702 | 0.0338 | 0.0320 | 0.944 |
| classification tabarena_363704 | 0.2168 | 0.2087 | 0.962 |
| classification tabarena_363711 | 0.1162 | 0.1162 | 1.000 |

Source: `stage1/scoring_errors.csv`. The ratio column divides the two unrounded 2-seed means (`scoring_error_mean`); the
GMR in 7.3 averages per-seed log ratios, so the two can differ slightly.

Measured: on regression, `bea` improved five tasks by small amounts (airfoil 0.939 is the largest) and broke three:
yacht (1.366), car (1.308) and tabarena_363625 (1.057). The large losses outweigh the small gains, hence the regression
GMR of 1.0719. On classification, `bea` changed four tasks slightly for the better and one for the worse even though the
classification form is designed to be nearly inert. Hypothesis (not tested): the classification differences come from
a changed training path (the adaptation network's dropout consumes random draws, and the early-stopping epoch can move)
rather than from \( \delta \) itself; the per-epoch `adapted_mass` and the size of \( \delta \) were recorded per unit
but not summarised (not recorded in the summary files).

### 7.5 The post-hoc top-5 reading

Under top-5 averaging, `bea_top5` vs `be_top5` is 0.9815 overall and 0.9786 on regression, and `bea_top5` vs TabPFN v2 on
regression is 0.9736 (4/0/4). On yacht the direction flips: pick-1 `bea` is worse than `be` (0.0639 vs 0.0468), top-5
`bea` is better (0.0416 vs 0.0508). These rows were declared as reference rows, not as a rule. Reading them as support
for `bea` after the rule failed would be a post-hoc reading, and the same averaging under selAB_top5 gives 0.9961 (all)
and 1.0063 (regression).

### 7.6 Framing issue: the adaptation term reads the query embedding

\( \delta_\theta \) receives \( h_q \) directly, not only the difference \( h_q - h_i \) and the case. It can therefore
learn a correction that depends on the query alone, which is the same bypass risk the diagnosis plan raised for the
pair forest's \( [a, b, a - b] \) input (H6). The plan's value term (S1-3) had restricted the input to the difference
and the case label for this reason; the declared `bea` (section 16) follows the code and includes \( h_q \) and
\( h_i \). No S0-4-style case-replacement test was run on `bea`, so whether its correction depends on the named cases is
not known. The per-case contributions \( \bar c_i \) are exposed (`retrieve(..., contributions=True)`), so the
prediction still decomposes as \( \sum_i \bar w_i \bar c_i \) over named cases, but a contribution that mostly encodes
the query would not be a case-based explanation.

The input restriction was not the only part of the plan's S1-3 that the declared `bea` dropped. The plan's S1-3 keep
rule required, on the scoring rows, a regression GMR against the parent of at most 0.97 together with a regression
wrong-direction rate below 35%, classification not worse (GMR at most 1.01), and a permutation test with GMR at least
1.10 (diagnosis plan, section 4.2). The declared `bea` rule (DECLARATION 16.4) is GMR at most 0.98 against `be` on all
16 tasks, with the regression subset as a pre-stated secondary reading; it contains none of these conditions.

---

## 8. Final comparison on the evaluation seeds (Stage 2, declared 2026-12-14)

### 8.1 Protocol

`be_eval` runs the 32 `be` configurations on each evaluation seed (50, 51, 52) on all 29 tasks, each trained as a `be`
screen unit (300 epochs, patience 40, early stopping on half A). Selection is the evaluation-time selAB (section 2);
`be_eval_top5` averages the best five, `be_eval_pick1` is the best single configuration. In round 5, CatBoost, TabM and
ModernNCA-q got the same treatment on their own 32-point grids (`catboost_eval`, `tabm_eval`, `mnca_eval`). TabPFN v2 is
untuned. The `ac` line is the recorded per-task `ac` configuration (chosen earlier on the development seeds), and
`ac + pair RF` is its evaluation-seed counterpart of rf4 (adapter option chosen on the evaluation seed's validation
rows). `pairrf_F` is the earlier F retrieval core plus the pair RF, the best earlier NN-kNN pipeline of the diagnosis
plan. Unlike `be_eval` and the round-5 arms, the recorded lines (`ac`, `ac` + pair RF, `pairrf_F` and the recorded
native winners) early-stopped on all validation rows of the evaluation seed, not on half A (`stage2/summary.md`;
section 2). Every baseline cell's split digest and test size were checked against the `be_eval` units (662 checks).

### 8.2 Main table

| A | vs B | scope | tasks | W/T/L | GMR (A/B) |
|---|---|---|---:|---|---:|
| `be_eval_top5` | TabPFN v2 | all | 29 | 10/2/17 | 0.9973 |
| `be_eval_top5` | TabPFN v2 | classification | 14 | 6/2/6 | 0.9550 |
| `be_eval_top5` | TabPFN v2 | regression | 15 | 4/0/11 | 1.0385 |
| `be_eval_top5` | TabPFN v2 | outside the screen | 13 | 4/2/7 | 1.0023 |
| `be_eval_top5` | CatBoost (same treatment) | all | 29 | 18/2/9 | 0.8474 |
| `be_eval_top5` | CatBoost (same treatment) | classification | 14 | 10/2/2 | 0.7048 |
| `be_eval_top5` | CatBoost (same treatment) | regression | 15 | 8/0/7 | 1.0063 |
| `be_eval_top5` | CatBoost (same treatment) | outside the screen | 13 | 6/2/5 | 0.8040 |
| `be_eval_top5` | TabM (same treatment) | all | 29 | 15/3/11 | 0.9902 |
| `be_eval_top5` | TabM (same treatment) | classification | 14 | 9/3/2 | 0.9664 |
| `be_eval_top5` | TabM (same treatment) | regression | 15 | 6/0/9 | 1.0130 |
| `be_eval_top5` | TabM (same treatment) | outside the screen | 13 | 2/3/8 | 1.0286 |
| `be_eval_top5` | ModernNCA-q (same treatment) | all | 28 | 18/2/8 | 0.9761 |
| `be_eval_top5` | ModernNCA-q (same treatment) | classification | 13 | 8/2/3 | 0.9769 |
| `be_eval_top5` | ModernNCA-q (same treatment) | regression | 15 | 10/0/5 | 0.9754 |
| `be_eval_top5` | ModernNCA-q (same treatment) | outside the screen | 13 | 5/1/7 | 1.0041 |
| `be_eval_top5` | `ac` | all | 29 | 26/0/3 | 0.7008 |
| `be_eval_top5` | `ac` | classification | 14 | 13/0/1 | 0.5464 |
| `be_eval_top5` | `ac` | regression | 15 | 13/0/2 | 0.8841 |
| `be_eval_top5` | `ac` | outside the screen | 13 | 10/0/3 | 0.5810 |
| `be_eval_top5` | `ac` + pair RF | all | 29 | 25/1/3 | 0.8658 |
| `be_eval_top5` | `ac` + pair RF | classification | 14 | 12/1/1 | 0.7892 |
| `be_eval_top5` | `ac` + pair RF | regression | 15 | 13/0/2 | 0.9440 |
| `be_eval_top5` | `ac` + pair RF | outside the screen | 13 | 9/1/3 | 0.8341 |
| `be_eval_top5` | `pairrf_F` (F + pair RF) | all | 29 | 24/2/3 | 0.8918 |
| `be_eval_top5` | `pairrf_F` (F + pair RF) | classification | 14 | 11/2/1 | 0.8349 |
| `be_eval_top5` | `pairrf_F` (F + pair RF) | regression | 15 | 13/0/2 | 0.9484 |
| `be_eval_top5` | `pairrf_F` (F + pair RF) | outside the screen | 13 | 9/1/3 | 0.8737 |
| `be_eval_top5` | `be_eval_pick1` | all | 29 | 22/3/4 | 0.9725 |

Source: `stage2/summary.md` (also `stage2/comparisons.csv`). ModernNCA-q is not defined on classification
tabarena_363702 (no numeric column), hence 28 tasks.

### 8.3 By task type

Classification: `be_eval_top5` has the lower error against every baseline under the same treatment (TabPFN v2 0.9550,
CatBoost 0.7048, TabM 0.9664, ModernNCA-q 0.9769). Regression: it is behind TabPFN v2 (1.0385, 4/0/11), level with
CatBoost (1.0063) and TabM (1.0130), and ahead of ModernNCA-q (0.9754). The 4 regression wins against TabPFN v2 are car,
regression wine, student_performance and tabarena_363675 (0.3993 vs 0.3994); the largest losses are yacht, body_fat,
airfoil and energy_efficiency (per-task table below).

### 8.4 Tasks outside the development screen

On the 13 tasks that did not enter the `be` screen, `be_eval_top5` is level with TabPFN v2 (1.0023) and ModernNCA-q
(1.0041), behind TabM (1.0286, 2/3/8) and ahead of CatBoost (0.8040). Against TabM and ModernNCA-q the result is less
favourable outside the screen than on all tasks (0.9902 and 0.9761). These 13 tasks contain zebra and the
five small classification tasks of the diagnosis plan's family C (iris, wine, balance, breast_cancer, zebra_special),
where results differ by 0-2 rows per seed.

### 8.5 Per-task test errors (3-seed means)

| task | in screen | `be_eval_top5` | TabPFN v2 | CatBoost (same treatment) | TabM (same treatment) | ModernNCA-q (same treatment) | `ac` | `ac` + pair RF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| classification balance | no | 0.0027 | 0.0053 | 0.1173 | 0.0000 | 0.0000 | 0.0053 | 0.0053 |
| classification breast_cancer | no | 0.0234 | 0.0205 | 0.0292 | 0.0234 | 0.0322 | 0.0292 | 0.0292 |
| classification digits | yes | 0.0139 | 0.0148 | 0.0269 | 0.0185 | 0.0167 | 0.0167 | 0.0148 |
| classification iris | no | 0.0556 | 0.0333 | 0.0222 | 0.0444 | 0.0333 | 0.0333 | 0.0333 |
| classification tabarena_363614 | yes | 0.0100 | 0.0134 | 0.0189 | 0.0134 | 0.0100 | 0.0156 | 0.0134 |
| classification tabarena_363623 | yes | 0.0348 | 0.0342 | 0.0432 | 0.0414 | 0.0430 | 0.0646 | 0.0440 |
| classification tabarena_363626 | yes | 0.2480 | 0.2520 | 0.2530 | 0.2490 | 0.2490 | 0.2550 | 0.2570 |
| classification tabarena_363681 | yes | 0.2579 | 0.2755 | 0.2689 | 0.2629 | 0.2691 | 0.3101 | 0.2789 |
| classification tabarena_363702 | yes | 0.0379 | 0.0354 | 0.0426 | 0.0389 | - | 0.0426 | 0.0442 |
| classification tabarena_363704 | yes | 0.2195 | 0.2125 | 0.2299 | 0.2217 | 0.2247 | 0.2369 | 0.2360 |
| classification tabarena_363711 | yes | 0.1118 | 0.1101 | 0.1089 | 0.1136 | 0.1183 | 0.1254 | 0.1295 |
| classification wine | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0093 | 0.0370 | 0.0370 |
| classification zebra | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3333 | 0.0000 |
| classification zebra_special | no | 0.0152 | 0.0379 | 0.0303 | 0.0379 | 0.0076 | 0.3864 | 0.0530 |
| regression abalone | yes | 0.6440 | 0.6360 | 0.6595 | 0.6521 | 0.6483 | 0.6451 | 0.6538 |
| regression airfoil | yes | 0.1891 | 0.1708 | 0.2163 | 0.2096 | 0.2021 | 0.2406 | 0.2443 |
| regression body_fat | no | 0.6246 | 0.5524 | 0.5881 | 0.5715 | 0.6126 | 0.6161 | 0.6042 |
| regression car | yes | 0.1813 | 0.2295 | 0.1698 | 0.1784 | 0.1782 | 0.2253 | 0.2007 |
| regression diabets | no | 0.7266 | 0.6908 | 0.7225 | 0.7161 | 0.7106 | 0.6918 | 0.7357 |
| regression energy_efficiency | no | 0.0473 | 0.0439 | 0.0366 | 0.0471 | 0.0509 | 0.0573 | 0.0451 |
| regression student_performance | no | 0.3933 | 0.3963 | 0.3987 | 0.4068 | 0.4349 | 0.4221 | 0.3945 |
| regression tabarena_363625 | yes | 0.3025 | 0.2879 | 0.2874 | 0.2827 | 0.3185 | 0.3476 | 0.3509 |
| regression tabarena_363631 | no | 0.1507 | 0.1401 | 0.1607 | 0.1482 | 0.1496 | 0.1608 | 0.1666 |
| regression tabarena_363675 | no | 0.3993 | 0.3994 | 0.3946 | 0.3962 | 0.3991 | 0.4055 | 0.4095 |
| regression tabarena_363686 | yes | 0.3255 | 0.3089 | 0.3287 | 0.3315 | 0.3303 | 0.3564 | 0.3530 |
| regression tabarena_363693 | yes | 0.6647 | 0.6460 | 0.6974 | 0.7125 | 0.6743 | 0.7137 | 0.7041 |
| regression tabarena_363705 | no | 0.3473 | 0.3361 | 0.3479 | 0.3465 | 0.3551 | 0.4073 | 0.3623 |
| regression wine | yes | 0.7041 | 0.7747 | 0.7350 | 0.7424 | 0.7091 | 0.7192 | 0.7138 |
| regression yacht | yes | 0.0789 | 0.0546 | 0.0773 | 0.0575 | 0.0824 | 0.1436 | 0.0810 |

Source: `stage2/per_task.csv` (capped rows; columns `be_eval_top5`, `tabpfn8`, `catboost_eval_top5`, `tabm_eval_top5`,
`mnca_eval_top5`, `ac`, `ac_rf`).

`be_eval_top5` loses to `ac` on 3 tasks: classification iris, regression body_fat and regression diabets.

### 8.6 What the like-for-like treatment of the baselines changed

Giving the baselines the same 32-configuration search per evaluation seed, half-A early stopping and top-5 averaging
improved each of them against its recorded single winner, and reduced `be`'s lead:

| baseline | `be_eval_top5` vs recorded winner | `be_eval_top5` vs same treatment | treatment's own effect (`<arm>_top5` vs recorded winner) |
|---|---:|---:|---:|
| CatBoost | 0.8189 (20/1/8) | 0.8474 (18/2/9) | 0.9663 (17/4/8) |
| TabM | 0.9293 (18/3/8) | 0.9902 (15/3/11) | 0.9385 (21/2/6) |
| ModernNCA-q (28 tasks) | 0.9509 (21/2/5) | 0.9761 (18/2/8) | 0.9742 (18/6/4) |

Source: `stage2/summary.md`. The recorded winners early-stopped on all validation rows of the evaluation seed; the
same-treatment arms on half A (section 2).

The largest change is against TabM, which moved from "ahead" (0.9293) to "level" (0.9902). Without this round, the
comparison would have credited `be` with a gain that came from selection and averaging, not from the model.

Reference rows that help read the TabPFN v2 gap and the ModernNCA comparison (all tasks unless stated):

| A | vs B | scope | tasks | W/T/L | GMR (A/B) |
|---|---|---|---:|---|---:|
| `tabm_eval_top5` | TabPFN v2 | all | 29 | 7/4/18 | 1.0072 |
| `mnca_eval_top5` | TabPFN v2 | all | 28 | 8/2/18 | 1.0194 |
| `catboost_eval_top5` | TabPFN v2 | all | 29 | 9/2/18 | 1.1770 |
| `be_eval_pick1` | `mnca_eval_pick1` | all | 28 | 23/1/4 | 0.9702 |
| `be_eval_pick1` | `mnca_eval_pick1` | regression | 15 | 15/0/0 | 0.9458 |

Source: `stage2/summary.md` (round 5 block). Every same-treatment baseline also trails TabPFN v2 or is level with it
overall, as `be_eval_top5` is (0.9973). Under pick-1 on both sides, `be` has the lower error than ModernNCA-q on all 15
regression tasks.

### 8.7 Secondary metrics, including retrieval metrics (round 8, declared 2026-12-15)

Prediction metrics (`be_eval_top5` vs each baseline's top-5 line or TabPFN v2; GMR for error-like metrics, mean
difference A - B for bounded scores):

| metric | scope | vs TabPFN v2 | vs CatBoost | vs TabM | vs ModernNCA-q |
|---|---|---|---|---|---|
| accuracy, mean difference | classification | +0.0010 (6/2/6) | +0.0115 (10/2/2) | +0.0025 (9/3/2) | +0.0016 (8/2/3) |
| AUC, mean difference | classification | +0.0028 (6/2/6) | +0.0085 (12/2/0) | +0.0009 (7/3/4) | +0.0037 (8/4/1) |
| log-loss, GMR | classification | 0.7749 (6/0/8) | 0.4736 (10/0/4) | 0.7654 (8/0/6) | 2.0436 (8/0/5) |
| RMSE, GMR | regression | 1.0385 (4/0/11) | 1.0063 (8/0/7) | 1.0130 (6/0/9) | 0.9754 (10/0/5) |
| MAE, GMR | regression | 1.0759 (2/0/13) | 0.9916 (11/0/4) | 0.9842 (10/0/5) | 0.9717 (12/0/3) |
| 1 - R², GMR | regression | 1.0786 (3/0/12) | 1.0127 (8/0/7) | 1.0261 (6/0/9) | 0.9514 (10/0/5) |

Source: `stage2/metrics.md` (capped block).

Two readings. (1) Against TabPFN v2 on regression, the MAE gap (1.0759, 2/0/13) is larger than the RMSE gap (1.0385), so
the regression deficit is not carried by a few large errors (a description, not a tested cause). (2) The log-loss GMR
against ModernNCA-q (2.0436) contradicts its W/T/L (8/0/5): in `stage2/metrics_per_task.csv` the 3-seed mean log-loss on
classification zebra is 0.0018 for `be` and 0.0000 for ModernNCA-q (rounded), and that one task dominates the geometric
mean.

Retrieval metrics. Relevance is a proxy: a training case is relevant to a test query when it has the same label
(classification) or a target within 0.25 train-standardised units (regression). For `be` the ranking is the mean
attention (top-5: the mean over the 5 configurations of their mean attention); for ModernNCA-q it is its own neighbour
weights; `knn` is the plain Euclidean distance on the preprocessed inputs. Mean difference A - B over tasks (W/T/L,
higher is better):

| metric | `be_eval_top5` vs ModernNCA-q (25 tasks) | `be_eval_top5` vs plain kNN (29 tasks) |
|---|---|---|
| Precision@1 | +0.0018 (12/4/9) | +0.0987 (25/1/3) |
| Precision@5 | +0.0045 (13/0/12) | +0.1414 (29/0/0) |
| Precision@10 | +0.0164 (21/1/3) | +0.1454 (29/0/0) |
| nDCG@10 | +0.0105 (20/0/5) | +0.1277 (29/0/0) |
| MRR | -0.0002 (13/1/11) | +0.0717 (25/0/4) |
| Recall@10 | +0.0048 (19/1/5) | +0.0315 (29/0/0) |
| Hits@10 | -0.0007 (5/9/11) | +0.0100 (15/3/11) |

Source: `stage2/metrics.md` (capped block). ModernNCA-q retrieval cells are missing or not applicable on 4 of the 29
tasks (`stage2/metrics.md`, section "Missing and not applicable").

The retrieval quality of `be` and ModernNCA-q is nearly the same under this proxy; both rank same-label or close-target
cases far higher than plain kNN.

---

## 9. Analysis

### 9.1 Where the gain along the line comes from

| step | measured effect | where measured | strength of evidence |
|---|---|---|---|
| `ac` to `wide` (learned encoder, one metric) | `wide` vs `ac` 0.8942 (11/1/4) | development, 16 tasks, 2 seeds | moderate; one comparison, paired by count not by configuration |
| inside `wide`: PLR | 0.8578 (8/1/7) | factorial, 16 tasks | moderate on GMR, weak on W/T/L |
| inside `wide`: width 256 vs 32 | 0.8695 (12/1/3) | factorial, 16 tasks | moderate |
| inside `wide`: weight decay + dropout | 1.0357 (6/0/10) | factorial, 16 tasks | no effect shown |
| `wide` to `wide2` (ModernNCA alignment) | 0.9656 (6/0/10) | development, 16 tasks | weak and mixed |
| `wide2` to `be` (shared-weight ensemble) | 0.8686 (12/2/2) | development, 16 tasks, paired configurations | the strongest single step |
| selection: pick-1 to selAB_top5 | `be_selAB_top5` vs `be` 0.9707 (11/2/3); evaluation `be_eval_top5` vs `be_eval_pick1` 0.9725 (22/3/4) | development and evaluation | moderate; the same treatment also helps the baselines (8.6) |
| whole line on evaluation seeds | `be_eval_top5` vs `ac` 0.7008 (26/0/3); vs `ac` + pair RF 0.8658 (25/1/3); vs `pairrf_F` 0.8918 (24/2/3) | evaluation, 29 tasks, 3 seeds | the clearest result of the week, but the 16 screen tasks informed the design, and the recorded NN-kNN lines early-stopped on all validation rows while `be_eval` used half A (section 2) |
| reuse stage on each core | 0.8967, 0.9286, 0.9788, 1.0329 | development | measured; causes are hypotheses (6.5) |
| adaptation term (`bea`) | 1.0298 (9/3/4) | development | not supported in this form |

The gains of the representation step and the ensemble step were measured on different comparisons; they were not
crossed in one factorial, so their sum is not established. Part of the factorial's PLR effect was measured on
standardised inputs, which section 4.7 identified as a poor match for high PLR frequencies.

### 9.2 What was lost

`wide`, `wide2`, `be` and `bea` keep the case-activation and label-vote layers of NN-kNN. They replace the per-feature
distance and the per-case feature weights by an encoder and one distance in embedding space. What remains inspectable:

| model | per-feature distance | per-case feature weight | per-case bias | case attention | label vote | adaptation term |
|---|---|---|---|---|---|---|
| `ac` | yes (input columns with `raw`; 16 MLP features with `mlp`) | yes (row \( W_n \)) | yes (always) | yes (one softmax) | yes | no (the pair RF is an optional post-hoc stage) |
| `ac` + pair RF | yes | yes | yes | yes (top 10 used by the forest) | yes, with forest-corrected contributions | post hoc, reads the query representation |
| `wide` | no (a distance in a learned embedding; per-dimension terms are embedding dimensions, not features) | no | optional (searched on/off) | yes (one softmax) | yes | no |
| `wide2` | no | no | optional (on in about 1/4 of the draws) | yes (one softmax) | yes | no |
| `be` | no | no | optional (on in 10 of 32 configurations) | yes, as the mean of 8 or 16 member attentions; each member's attention is also available | yes | no |
| `bea` | no | no | optional (as `be`) | yes, as in `be` | yes, with adapted contributions \( \bar c_i \) | yes, jointly trained, reads \( h_q \) |

Source: model code (sections 3.1, 4.2, 5.1, 6.1, 7.2).

Earlier evidence on what the removed per-case components contributed (earlier studies, evaluation seeds; diagnosis plan
section 2.3, quoting weekly report section 16). On the 29-task aggregate, removing the per-case components from the
`ac` retrieval core did not hurt measurably: without the per-case bias 9/3/17 (GMR 0.9738), with shared instead of
per-case weights 14/1/14 (1.0100), without both 11/0/18 (1.0267). On the 15 regression tasks, retrieval only, removing
both gave 2/0/13, GMR 1.1054, Holm-adjusted p 0.0079; the unadjusted comparison of "both removed" against "shared
weights" (0/0/15, GMR 1.0905, p 0.0001) points to the per-case weights. With the pair RF, removing the bias gave 17/6/6,
GMR 0.9570 (raw p 0.048, Holm 0.1919), so there the bias was, in direction, harmful. These results are from the `ac`
line, not from an ablation inside `be`; they say that the per-case weights carried measurable accuracy on regression
retrieval, which the new cores no longer have in that form.

How often the selected `be` models use the bias: in the 87 (task, seed) cells of Stage 2, 135 of the 435 top-5 member
slots and 26 of the 87 pick-1 choices have the per-case bias on; 75 of the 87 top-5 cells include at least one member
with the bias on (counted from `stage2/choices.csv` and `configs/t1/sota_gap_20261213/stage1/be.json`).

Explanations that no longer exist in `be`: "case \( n \) is near because it matches on features \( j_1, j_2 \)", and
"case \( n \) weights feature \( j \) more than case \( m \) does". `ac` offered these in input-column terms on the 19
tasks where it used raw inputs; on the other 10 (`representation = mlp`, DECLARATION section 8) its features were
already the 16 MLP outputs. Explanations that remain: "the prediction is this weighted vote of these named cases", "case \( n \) has a learned prior weight \( b_n \)" (when the bias is on), and, for
`bea`, "case \( n \)'s label was adjusted by \( \delta \)". The retrieval metrics (8.7) say that the named cases are as
label-consistent as ModernNCA's and far more than plain kNN's.

### 9.3 Is `be` still NN-kNN?

Structural answer. `be` keeps NN-kNN's case base (every training row is a stored case), its case activation of the
form "bias minus distance over a temperature, softmax over all eligible cases", its leave-one-out training, and its
label vote. It does not keep NN-kNN's distance layer (per-feature, per-case weighted differences in input space) or its
feature-weight layer. With the bias off and \( k = 1 \), `wide2` in its parity configuration reproduces ModernNCA-q
(parity test and parity arm, section 5.2 and 5.4). With 8 or 16 members, `be` is a ModernNCA-style retrieval core with
a TabM-mini shared-weight ensemble, inside NN-kNN's case-vote frame; the per-case bias is NN-kNN's one remaining
case-level parameter, and it is optional.

Consequence for positioning. The most accurate model of this line (`be`) and the most NN-kNN-specific model (`ac`, with
or without the adapter) are not the same model. On the evaluation seeds the gap between them is large (GMR 0.7008
retrieval only; 0.8658 with the adapter). Options left open (not decided here):

- present `be` as the main model, framed as NN-kNN's case-vote frame with a learned metric and an internal ensemble, and
  state plainly that its retrieval core follows ModernNCA;
- present `ac` (with or without the adapter) as the NN-kNN model, with `be` as an accuracy reference that shows what the
  case-vote frame reaches with a learned metric;
- build a core that keeps a per-feature distance structure inside a wide model (section 10), which has not been tried.

### 9.4 Why regression still trails TabPFN v2

Measured: on the evaluation seeds `be_eval_top5` vs TabPFN v2 on regression is 1.0385 (4/0/11), MAE 1.0759 (2/0/13).
The largest per-task ratios are yacht (0.0789 vs 0.0546), body_fat (0.6246 vs 0.5524), airfoil (0.1891 vs 0.1708) and
energy_efficiency (0.0473 vs 0.0439).

Explanations tested and not supported:

| explanation | test | result |
|---|---|---|
| local-constant read-out (H2) | S0-3 local linear correction on `ac`, family A | `ll` vs rf4 1.0540; `ll_rf` 1.0665: not the main cause (on `ac`) |
| skewed regression targets (H9) | S0-12 Spearman \( \rho \) of absolute skew vs gap to TabPFN (on `ac` + pair RF, \( \ln(e_{rf4}/e_{TabPFN}) \)) | 0.186: no target-transform arm (on `ac` + pair RF) |
| the label range of a weighted mean (section 16 "H7") | `bea` vs `be` | 1.0298 all, 1.0719 regression: not supported in this form |
| a post-hoc case-difference adapter on the strong core | `be_rf` vs `be` | 1.0329: no gain |
| TabPFN v2 as the reuse stage on `be`'s cases | `be_pfn` vs TabPFN v2 | 1.0395: route dropped |
| in-sample adapter training (H6c) | S0-10 on `ac` | 1.0020 and 1.0543: not supported |

Neither H2 nor H9 was tested on `be`; both rows above were measured on the `ac` core (S0-12 on `ac` + pair RF). Not
tested in this line: a larger case base (the cap-off rerun is in progress), a correction whose input excludes the
query embedding, and a prior-fitted component other than TabPFN v2 on retrieved cases. The diagnosis plan's hypothesis
H4 (prior-fitted models dominate in the small-data regime) remains a hypothesis.

### 9.5 Limits

- The design was informed by 16 of the 29 tasks (the Stage 1 screen), and all 29 tasks had been used in earlier
  development. The 13 tasks outside the screen are not clean held-out tasks.
- Stage 1 decisions rest on 2 development seeds, scored on half B of the validation rows (often small: yacht's half B
  has 31 rows, tabarena_363614's 75, tabarena_363626's 84; `stage1/be_pfn_rows.csv`). Stage 2 rests on 3 evaluation
  seeds. No significance test was run.
- `stage1/summary.md` reports 2 missing Stage 1 units and points to `missing.csv`, but no `stage1/missing.csv` exists, so
  their identity is not recorded. Verdicts are printed on the tasks complete on both sides (DECLARATION 10.4); read
  the `tasks` column of each row.
- The Stage 2 comparisons with the recorded lines (`ac`, `ac` + pair RF, `pairrf_F`, the recorded native winners) are
  not on one stopping protocol: those lines early-stopped on all validation rows of the evaluation seed, `be_eval` on
  half A (section 2).
- TabPFN v2 is the only prior-fitted baseline (8 estimators, untuned). TabPFN-2.5 and RealMLP were not included.
- All numbers are under the 3,000-row training cap, which binds on 5 tasks.
- The selection rule for `be_eval` (selAB_top5) was decided on `wide2`, and section 11's own rule had dropped top-5 for
  `be` (section 5.5).
- There is no confirmatory study on new tasks; the diagnosis plan estimated that showing a significant 5% advantage over
  CatBoost would need about 150-170 new tasks (diagnosis plan, section 4.5).

---

## 10. Timeline, open questions and candidate next steps

### 10.1 Timeline

| date | step | what its result triggered |
|---|---|---|
| 2026-11-26 to 2026-12-07 | the all-case grid (`ac`), the audit families of `allcase_fix` (2026-12-06), and `ac` + pair RF on the evaluation seeds (2026-12-07) | the starting point and the reference lines of Stage 2 |
| 2026-12-13 | diagnosis plan: `ac` retrieval only trails CatBoost (1.18), TabM (1.34) and TabPFN v2 (1.47); hypotheses H1-H11 | Stage 0 probes and Stage 1 arms declared |
| 2026-12-13 | Stage 0 probes S0-2, S0-3, S0-4, S0-6, S0-7, S0-9, S0-10, S0-11, S0-12 | no reuse-stage fix helped; work moved to the core |
| 2026-12-13 | round 1: `wide`, its factorial, `ac_hyg`, `acd`, the pair RF on `ac` and `wide` | `wide` vs `ac` 0.8942, but vs the then-reference `mnca_q` 0/0/15 (1.1975) |
| 2026-12-13 | code reading of `wide` against ModernNCA-q (eight differences) | round 2 declared: `wide2`, `wide2_par`, `mnca_s1`, `be` |
| 2026-12-13 | round 2 results: parity 1.0033; leak 0.8601; `be` vs `wide2` 0.8686 | `be` kept; the old ModernNCA reference relabelled "leaky" |
| 2026-12-13 | section 11 (top-k) and section 12 (selection rules) | selAB_top5 chosen for later rounds |
| 2026-12-13 | round 3: TabPFN v2 on `be`'s cases | route dropped (1.0395) |
| 2026-12-14 | round 4: `be` on the evaluation seeds | level with TabPFN v2 overall, behind on regression |
| 2026-12-14 | round 5: baselines under the same treatment | `be`'s lead over TabM, ModernNCA-q and CatBoost shrank (8.6) |
| 2026-12-14 | round 6: `bea` | not supported (1.0298); not carried forward |
| 2026-12-14 | round 7: cap off, one pass | in progress; no numbers here |
| 2026-12-15 | round 8: secondary and retrieval metrics | `be`'s retrieval matches ModernNCA-q's under the proxy; MAE gap to TabPFN v2 larger than the RMSE gap |

Sources: DECLARATION section headers (declaration dates), `stage1/summary.md`, `stage2/summary.md`, diagnosis plan.
The exact dates of the earlier `ac` studies are taken from their study names.

The round-1 side arms on the `ac` core passed their own rules (`ac_hyg` vs `ac` 0.9580, `acd` vs `ac` 0.9587;
`ac_hyg100` vs `ac_hyg` 1.0001, so the larger budget did not matter) but were not carried into later rounds; the reason
is not recorded in the declaration.

### 10.2 Open questions and candidate next steps (untested)

- A core that keeps a per-feature distance structure inside a wide model: for example, per-column embeddings (PLR per
  column already exists) with a distance that sums per-column terms, possibly with per-case or per-member column
  weights. This would restore "which features made this case near" while keeping the learned representation. It has
  not been implemented or tested.
- An adaptation term whose input excludes the query embedding (the plan's S1-3 value term), with a case-replacement test
  like S0-4.
- A `bea` variant whose classification term is not saturated (the declaration names \( \delta \) multiplied by \( a \)
  as the first candidate).
- Whether the ensemble's gain comes from metric variance, selection noise or smoother attention (6.3); an
  effective-neighbour count and a member-disagreement measure would separate them.
- The cap-off comparison (in progress) and the case-base size question (S0-8 was not run).
- A confirmatory study on new tasks, with the baseline set and metrics declared beforehand.

---

## Appendix A. Search spaces and training budgets

Budget for every Stage 1 and Stage 2 unit of the arms below: at most 300 epochs, patience 40, early stopping and
best-state restore on validation half A of the unit's own seed. Every arm has 32 configurations. The Stage 2 `ac` line
is not such a unit: it is the recorded `allcase_fix_20261206` unit, which early-stopped on all validation rows of the
evaluation seed (section 2).

| arm | family | configurations | fixed settings | searched values |
|---|---|---|---|---|
| `ac` | `nnknn_ac` | full grid, 2 x 2 x 2 x 4 = 32 | `pre_topk_mask` false, `top_k` 10 (unused), batch 64, Adam, weight decay 1e-5, total-norm clip 0.5, `lr_glocal` = `lr_case`, `lr_feature` = 0.1 `lr_case`, MLP 32-16 without dropout, bias start = mean 5th-neighbour distance, early stopping on the validation loss | representation {raw, mlp}; `lr_case` {0.001, 0.01}; S {1, 4}; \( \tau \) {0.25, 0.5, 1, 2} |
| `wide` | `nnknn_wide` | 32 random, seed 2026121311 | PLR on, AdamW, joint encoder pass, exact log-space class loss | see 4.4 |
| `wide_fact` | `nnknn_wide` | 8 cells x 8 paired draws, seed 2026121312 | as `wide`, `n_blocks` {1, 2} | PLR {off, on} x `dim` {32, 256} x (weight decay + dropout) {off, on} |
| `wide2` | `nnknn_wide2` | 32 random, seed 2026121321 | ModernNCA-q's switches (5.1) | see 5.1 |
| `wide2_par` | `nnknn_wide2` | 1 per task (the recorded ModernNCA-q winner's grid point) | `parity_params` | none |
| `be` | `nnknn_be` | the 32 `wide2` draws | members 8 (even index) or 16 (odd index) | as `wide2` |
| `bea` | `nnknn_bea` | the 32 `be` draws | `adapt_frac` 0.125, `adapt_topk` 256, `adapt_scale` \( -\ln(10^{-7}) \) | as `be` |
| `mnca_s1`, `mnca_eval` | `modernnca_q` | full grid, 32 | `d_block` 512, `weight_decay` 2e-4, temperature 1.0, `n_frequencies` 77, `frequency_scale` 0.0443, `d_embedding` 34 | `dim` {128, 512}; `n_blocks` {0, 1}; `dropout` {0.1, 0.3}; `lr` {0.01, 0.001}; `sample_rate` {0.3, 0.5} |
| `tabm_eval` | `tabm_native` | full grid, 32 | native inputs | `d_block` {64, 128}; `n_blocks` {1, 2}; `lr` {0.001, 0.003}; `weight_decay` {0, 0.001}; k {8, 16} |
| `catboost_eval` | `catboost_native` | full grid, 32 | native inputs, early stopping after 40 rounds | `depth` {4, 8}; `learning_rate` {0.03, 0.1}; `l2_leaf_reg` {1, 5}; `random_strength` {0, 1}; `iterations` {300, 600} |
| TabPFN v2 (`tabpfn8`) | - | 1 | 8 estimators, raw columns, ordinal categorical codes | none |

Sources: `tools/t1_sota_stage1.py` (`AC_GRID`, `_wide_draw`, `fact_configs`, `_wide2_draw`, `be_configs`,
`bea_configs`), `tools/t1_grid_search.nnknn_core_settings`, `model/common/core.py`, `model/t1/nnknn_wide2.ADAPT_FIXED`,
`configs/t1/native_baselines_20261208/legacy_classification.yaml` (`grids`), DECLARATION sections 9.2, 10.2, 14-16.

Pair random-forest adapter: \( K = 10 \) heaviest cases, leaf size {5, 20} x mode {res, ren}, 4 options chosen
cross-seed (Stage 1) or on the evaluation seed's validation rows (`ac` + pair RF in Stage 2); finalists are the 3 best
screen configurations of each seed (Stage 1).

## Appendix B. Glossary of arm names

| name | meaning |
|---|---|
| `ac` | the all-case NN-kNN core (`nnknn_ac`); in Stage 1 its 32-point grid on the development seeds, in Stage 2 the recorded per-task configuration |
| `acd` | `ac` with leave-one-out that also excludes cases at learned distance below 1e-8 (`loo = id_or_distance`) |
| `ac_hyg`, `ac_hyg100` | `ac` with training-loop options (stop metric, bias on/off, learned temperature, clipping, wider ranges); first 32 and all 100 random configurations |
| `rf4`, `rf5` | `ac` + pair RF with 4 adapter options, or with "no adapter" as a fifth (Stage 0) |
| `<core>_rf` | pair RF on a core's 3 finalists per seed (`ac_rf`, `wide_rf`, `wide2_rf`, `be_rf`) |
| `wide` | learned-encoder core, round 1 (`nnknn_wide`) |
| `wide_fact`, `fact_<factor>_<level>` | the PLR x width x regularisation factorial and its factor levels |
| `wide2` | the corrected core aligned with ModernNCA-q (`nnknn_wide2`) |
| `wide2_par` | `wide2` in ModernNCA-q's configuration with the task's recorded ModernNCA-q winner |
| `mnca_q` | the refit of an earlier study's ModernNCA-q winner (leaky reference) |
| `mnca_s1` | ModernNCA-q's 32-point grid under the Stage 1 protocol (fair reference) |
| `mnca_s1_w` | `mnca_s1`'s unit of the recorded winner's grid point (no choice) |
| `tabpfn8`, `tabpfn8_B` | TabPFN v2, 8 estimators, raw columns; `_B` = read on half B of the development seeds |
| `be` | `wide2` as a shared-weight ensemble of 8 or 16 members (`nnknn_be`) |
| `bea` | `be` with the jointly trained adaptation term (`nnknn_bea`) |
| `be_pfn`, `be_pfn_mix` | TabPFN v2 fitted per query on `be`'s top-k cases; its equal-weight mean with `be` |
| `<arm>_top3/5/8` | mean prediction of the best 3/5/8 configurations by the cross-seed ranking |
| `<arm>_selA`, `_selAB`, `_selAB_top5`, `_greedy` | the section 12 selection rules |
| `<arm>_oracle` | the best of 32 on the scoring seed's own half B (leaky, reference only) |
| `<arm>@R` | an arm's prediction read on the `be_pfn` rows R (at most 500 half-B rows) |
| `be_eval_top5`, `be_eval_pick1` | `be` on the evaluation seeds, top-5 average or best single configuration under evaluation-time selAB |
| `mnca_eval`, `tabm_eval`, `catboost_eval` (`_top5`, `_pick1`) | the baselines under `be_eval`'s treatment |
| `modernnca_q`, `tabm_native`, `catboost_native` | the recorded single winners of the earlier baseline study |
| `pairrf_F` | the earlier F retrieval core plus pair RF |
| `knn` | plain Euclidean nearest neighbours on the preprocessed inputs (retrieval metrics only) |
| `_full` | the same arm with the 3,000-row cap off (in progress) |
