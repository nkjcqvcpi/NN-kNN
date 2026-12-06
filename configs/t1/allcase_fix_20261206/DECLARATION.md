# All-case NN-kNN retrieval with and without the audit's fixes (2026-12-06)

**Exploratory, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a PI decision, unless it quotes an audit decision. Study
`allcase_fix_20261206_r760` (run root `runs/t1/allcase_fix_20261206_r760/`); summary in
`results/t1/allcase_fix_20261206_r760/` (tools/t1_allcase_fix_summary.py).

## Question

Does fixing the problems found by the mathematics audit (`main/reports/nnknn_math_technical_audit_2026-12-03.md`,
`main/reports/nnknn_math_gradient_audit_2026-12-03.md`) change the all-case NN-kNN retrieval? Measured on recorded
all-case units (`results/t1/audit_probe_20261205/report.md`): about 20% of the effective feature weights are negative,
12-17% of the all-case regression test queries have a collapsed top-1 case, the probability floor is never hit on
all-case retrieval. The retrieval (no adapter) is retrained with and without the fixes under the baseline-grid protocol.

## Code path

`model/t1/allcase_fix.py` (new; the shared core files `model/nnknn_model.py` and `model/common/core.py` are used, not
edited), reached from `tools/t1_grid_search.py` through opt-in branches only (`ALLCASE_FIX`: `prediction`,
`fit_candidate`, `fit_trial`'s active case count and diagnostics). No existing family, tool or unit changes identity or
numbers (tests against the grid module at commit 76ec052). Nothing related to Table 1.

Every family is one code path (`AllCaseFix`) over the grid's all-case `nnknn` candidate: `CoreConfig` through
`nnknn_core_settings` (batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10), `build_model`'s initialisation and
RNG use, `make_optimizer`'s groups (Adam, weight decay 1e-5), the batch order of `core.train_retrieval` (generator
seeded with the trial seed), gradient clipping 0.5, early stopping on the validation criterion with patience, best
state restored. `pre_topk_mask` is false in every candidate: softmax over every eligible case. Four switches:

| family | weighting | classification loss | training leave-one-out | case-bias penalty |
|---|---|---|---|---|
| `nnknn_ac` (control) | leaky | class_mass_floor | id | plain |
| `nnknn_acg` | glocal_fix | class_mass_floor | id | plain |
| `nnknn_acl` (classification only) | leaky | log_space | id | plain |
| `nnknn_acr` | relu | class_mass_floor | id | plain |
| `nnknn_acf` | glocal_fix | log_space | id_or_distance | centred |
| `nnknn_acft` | glocal_fix | log_space | id_or_distance | centred (tau re-selected) |

Exact definitions (F [S, D] = `glocal_weightor.feature_weights`, the shared patterns; G [N, S] = `glocal_weights`,
the per-case mixing; W [N, D] = the effective per-case feature weights; b = case biases; tau = temperature):

- **leaky** (the maintained GlocalFeatureWeight): `W = leaky_relu(G, 0.001) @ leaky_relu(F, 0.001)`; entries can be
  negative.
- **glocal_fix** (audit decision of 2026-12-04): `W = softmax(G, dim=-1) @ (softplus(F) / mean_d softplus(F))`: positive
  mean-one patterns mixed with simplex proportions, so every row of W is non-negative with mean exactly one.
  Initialisation: the model's own (F = ones for S = 1, i.e. W = ones; F ~ U[0, 1) drawn independently per pattern and
  feature for S > 1, i.e. independent relative profiles after the mean-one normalisation, as the audit advises; G = 1/S
  for every case, i.e. equal logits, equal proportions). G and F stay in their optimizer groups (G: case group, lr_case;
  F: glocal group, lr_glocal), now as logits and raw pattern values.
- **relu** (the minimal alternative): `W = relu(G) @ relu(F)`, nothing else. A clamped entry gets no gradient; with
  S = 1 a negative G_i makes the whole row 0, i.e. case i is at distance 0 from every query (the smoke shows this on
  yacht: the collapse survives the clamp; recorded as `w_cases_all_nonpositive_share`).
- **distance** (all families): the model's own elementwise form `d = sqrt(relu(sum_d W_nd (q_d - c_nd)^2))`
  (`NN_KNN_Model.retrieve`), batched over queries (evaluation chunks of at most 512 rows and 2^25 elements). No matrix
  expansion is used, so non-negative weights give exactly non-negative squared distances and an exact input duplicate is
  at distance exactly 0 (the earlier matrix form of model/t1/nnknn_variants.py had spurious non-zero self-distances).
- **score and attention**: `z = b - d`; `w = softmax((z - max z) / tau)` over the eligible cases; excluded cases get
  -inf before and 0 after the softmax, then the row is renormalised (exactly `NN_KNN_Model.retrieve`).
- **class_mass_floor** (maintained): `classification_class_mass_loss(P)`: NLL of `(P + 1e-8) / sum(P + 1e-8)` with `P`
  the class mass of the attention.
- **log_space** (audit decision): `-logsumexp(log_softmax(z / tau)[eligible cases of the query's class])` with
  `log_softmax` over every eligible case; averaged over the queries that have an eligible case of their own class; the
  others (no gradient under either loss) are left out and counted (`train_queries_left_out`). Regression keeps the MSE,
  so `nnknn_acl` on a regression task equals the control: it is refused there and not configured (14 classification
  tasks only).
- **id** (maintained in `core.train_retrieval`): a training query excludes its own case by its stable id (the training
  row index).
- **id_or_distance** (audit decision): also every stored case at learned distance below 1e-8 (training queries only;
  validation and test queries are not cases and exclude nothing). Counted per epoch (`train_distance_excluded_pairs`).
- **plain** penalty: `lambda_case_bias * mean(b^2)` (as `core.train_retrieval`); **centred** (audit decision):
  `lambda_case_bias * mean((b - mean b)^2)`. **Both are inert in this study**: every all-case winner has
  `lambda_case_bias = 0` (CoreConfig default; the grid has no such key), so the centred penalty of `nnknn_acf` and
  `nnknn_acft` changes nothing (recorded per unit: `spec.bias_penalty_active = false`). It is implemented and tested on a
  hand example only.
- **validation criterion** (early stopping and best state): the family's own loss on the validation rows with no
  exclusion, in `core.evaluate`'s chunks: control and the floor arms exactly `evaluate(...)['loss_pre']` (floored
  class-mass NLL / MSE); log-space arms the log-space NLL over the validation queries that have a case of their class.
- **bias warm start**: knn_mean (mean 5th nearest non-self learned distance) computed with the family's own weights
  (for the control the value `build_model` computes, bit for bit; tested).

The control equals `build_model` + `core.train_retrieval` bit for bit at the same settings and seed (tested on raw S=1,
raw S=4 and mlp S=4, classification and regression: same state, same validation curve, same predictions).

## Protocol

- 29 tasks (20 legacy + 9 transfer, the F group of the main table): dataset entries and splits copied verbatim from
  `configs/t1/grid_search_20261009.yaml` and `configs/t1/grid_transfer_20261013.yaml` (transfer: max_train 3000).
- Candidate = the task's all-case grid winner, read from `configs/t1/handoff_20261126/p1-allcase/allcase_grid_selection.json`
  (the validation-selected nnknn winners of review_gridallcase_r760, pre_topk_mask false, development seeds 20-21) and
  checked against that pack's `allcaseF/<task>.yaml` `core_by_dataset` and `nnknn_core_settings`: the same winners as
  the recorded all-case cores of handoff_allcaseF_r760.
- `<task>.yaml`: `selection: fixed`, families ac, acg, acl (classification), acr, acf; evaluation seeds 50, 51, 52;
  refit epochs/patience 300/40 (the baseline pack's, i.e. the source grids'); torch_threads 1.
- `<task>__acft.yaml`: `selection: grid` for `nnknn_acft`: tau in {0.25, 0.5, 1.0, 2.0}, the other keys of the winner;
  screen 60/15 on development seeds 20 and 21, 3 finalists refitted at 300/40, winner evaluated on 50, 51, 52 (the
  baseline pack's settings). Reason: mean-one weights change the distance scale (with S = 4 the maintained
  initialisation has expected weight 0.5, the fix 1), so the temperature chosen for the leaky weights is not neutral.
- Validation drives every choice; the test split is scored once per evaluation unit.
- Generated by `tools/t1_allcase_fix_configs.py` (`--check` compares the committed files).

## Recorded per evaluation unit

The grid's usual predictions, data and model state (`{model_state, info}`; `model.t1.allcase_fix.from_state` rebuilds
the model; `allcase_fix.retrieval(model, X)` returns the attention over the training cases in order, distances, scores
and representations, for the later pair random-forest adapter and case-based CDH; training rows as queries with
`query_case_ids` for leave-one-out), and `trial['allcase_fix_diagnostics']`: share of negative effective weight entries,
share of cases with one, share of zero entries, share of cases whose row is <= 0, most negative / mean entry; on the
test stream: queries whose top-1 case (highest attention) is at learned distance < 1e-8 without being an exact input
duplicate (count and share), collapsed non-duplicate pairs, duplicate pairs, median effective neighbours, test NLL
(classification: the grid's log loss with probabilities clipped at 1e-12, plus the log-space value). The fit record
(`info`) has the epochs run, best epoch, per-epoch history with the left-out and distance-excluded counts, the bias
warm start and the optimizer state.

## Audit decisions NOT covered

- Adam's coupled weight decay (1e-5) stays, as the audit decided; it also acts on the glocal logits and raw patterns.
- The adapter and synchronisation losses (L_near, F joint training) are untouched; F joint training is not rerun.
  This study is retrieval only; the later driver fits the pair-RF adapter and case-based CDH on top of these units.
- Entmax15 and pre-top-k are not used (softmax over every case in every family), so their decisions are not tested.
- Regression locality loss, regression target shape and adapter-only training mode: not part of the all-case
  retrieval trained here.
- The centred case-bias penalty is implemented but inert (lambda 0).
- The audit's optional per-case distance scale `exp(2 rho_i)` (next-sweep item 3) is not added: the decision of
  2026-12-04 is softplus/mean patterns with softmax mixing only.

## Deviations from the audit's decisions and why

Every deviation from the decisions, with its reason:

- Log-space loss: the audit defines it "for each query with an eligible correct-class case"; we average over those
  queries only (the batch mean of the floored loss also counts the others, which carry no gradient there). The
  validation criterion of the log-space arms is the same log-space NLL (not the floored one), so that training and
  checkpoint selection use one objective.
- Leave-one-out by distance applies to training queries only; validation and test queries are not cases.
- `nnknn_acr` is our addition (a minimal clamp to separate "positivity" from the new parameterisation, as the 2026-12-04
  impact note proposed); it is not an audit decision.
- Temperature: the audit's next-sweep item 2 calibrates tau from score gaps; we re-select it on validation over the
  all-case grid's own four values instead (`nnknn_acft`), keeping every other key fixed.
- The all-case winners were selected with refit 600/60 (review_gridallcase_r760); this pack refits at 300/40, the
  baseline pack's budget and the recorded all-case cores' (handoff_allcaseF_r760 core epochs 300/40).

## Cost

Measured on accel (one thread): synthetic 3000 training rows, 3 classes, S = 4: raw D = 20: 7.1 s/epoch (control),
6.8 (acf); raw D = 100: 25.0 / 25.5; mlp (D = 100 inputs): 8.6 / 8.7. The fixes cost nothing measurable. The recorded
plain nnknn of nnknn_variants_20261201_r760 (same elementwise distance, 87 units) took 3.07 CPU-h at a mean 102 epochs.
The pack has 130 fixed (family, task) cells and 29 acft grids (8 screen + 6 refit + 3 evaluation fits each, about 3.8
fixed cells' epochs): about 240 cell equivalents x 3 seeds, i.e. roughly 25-60 CPU-h on r760 depending on how many
epochs the all-case runs take (the smoke ran 117-300 epochs).

## Review notes

- No result is known when this declaration is written; the smoke (iris, yacht) is a sanity check only.
- On regression `nnknn_acf` differs from `nnknn_acg` only by the distance exclusion (and the inert penalty), so on a task
  without duplicate or collapsed training pairs the two are identical (yacht in the smoke).
- Smoke on accel (real CLI, iris and yacht, all families, seeds 50-52, sanity only): iris test error ac 0.0333,
  acg 0.0556, acl 0.0333, acr 0.0333, acf 0.0444, acft 0.0333 (tau 1.0 selected instead of 2.0); yacht RMSE (std.)
  ac 0.1436, acg/acf/acft 0.1753 (acft kept tau 0.5), acr 0.1446. Yacht's control has 67-83% negative weight entries
  and 32-82% of the test queries with a collapsed top-1 case; the relu clamp removes the negatives but not the collapse
  (83% zero entries, S = 1 rows clamped to 0, 54-85% collapsed top-1); the glocal fix removes both. On iris no weight
  turned negative. `nnknn_ac` against the recorded all-case core (retrieval-only arm of handoff_allcaseF_r760): iris
  tie on every seed, yacht mean |d| 4e-5.
