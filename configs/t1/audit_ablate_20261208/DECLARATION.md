# audit_ablate_20261208_r760: which points of the 2026-12-03 mathematics audit matter for T1?

Status: **exploratory, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a PI
decision. Declared 2026-12-08 before any unit of this study or of its pilot (`audit_ablate_pilot_20261208_r760`) was
run; no result is known. 3 evaluation seeds (50, 51, 52) on 29 tasks (14 classification, 15 regression); every
selection uses development seeds 20 and 21 and validation data only; the test stream is scored only by the evaluation
units, once.

Audit documents: `main/reports/nnknn_math_technical_audit_2026-12-03.md` and
`main/reports/nnknn_math_gradient_audit_2026-12-03.md`.

Code: `model/t1/audit_ablate.py` (switches, `AuditFix`, families `nnknn_aa_*`), opt-in families in
`tools/t1_grid_search.py` (`AUDIT_ABLATE`; no existing family changes), `tools/t1_audit_ablate.py` (pilot runner and
rule, config generator, job lines, pair-RF driver, summary), tests `tests/test_t1_audit_ablate_20261208.py`.

## 0. Scope of "change every point" (declared up front)

Every audit point that needs a change is implemented in the new opt-in module `model/t1/audit_ablate.py`, and the
combination of all of them is the family `nnknn_aa_all` (ALL). Three things stay as they are:

- `model/nnknn_model.py` and `model/common/core.py` are **not edited**: they are shared with the published Table 1.
- The existing default T1 families and finished units are not changed or retrained.
- The F pipeline (`model/t1/sync.py`) keeps ID-only leave-one-out, so the audit's distance exclusion (P5) is not
  applied to F.

So "every point changed" holds for the opt-in ALL family only. Making ALL the default for later T1 work is an owner
decision (open question), not part of this study.

## 1. Reused, never retrained

- From `allcase_fix_20261206_r760` (seeds 50-52): `nnknn_ac` (87 units, the control C), `nnknn_acg` (87), `nnknn_acl`
  (42), `nnknn_acr` (87), `nnknn_acf` (87), `nnknn_acft` (87). tau_acft per task is read from the acft evaluation units.
- Pair RF: on ac, `insert_clean_20261207_r760` arm `full`; on acft, `fix_pairrf_20261207_r760` arm `acft`. New pair-RF
  runs on the reused units are added only for acg (87); acl equals ac and acf is a reference row only, so neither gets
  pair RF. acg vs ac and acl vs ac are recomputed on the existing units and labelled as such.
- Winner facts: top_k 10 everywhere, pre_topk_mask false; 10 tasks use mlp representations (balance, breast_cancer,
  iris, 363614, 363704, wine-cls, abalone, airfoil, 363625, 363631), the other 19 raw; 8 tasks have S = 1 (balance,
  digits, 363711, wine-cls, car, 363631, wine-reg, yacht), the other 21 S = 4; lambda_case_bias 0 and no locality term.

## 2. Switches (model/t1/audit_ablate.py)

| switch | values | control (ac) | audited (ALL) |
|---|---|---|---|
| normalizer | softmax, entmax15_exact, entmax15_core | softmax | softmax |
| pre_topk | 0, K | 0 | 0 |
| weighting | leaky, relu, glocal_fix (+ glocal_fix_scale, phase 3) | leaky | glocal_fix |
| pattern_init | independent, identical | independent | independent |
| loo (training only) | id, id_or_distance, distance | id | id_or_distance |
| loss (classification) | class_mass_floor, log_space | floor | log_space |
| bias_penalty (+ lambda_case_bias) | none, plain, centred | none | centred |
| locality (regression, + lambda_expdist) | off, legacy, audited | off | audited |

`retrieve` takes its exclusion from its explicit arguments only (never from the loo switch or the module mode), so the
pair-RF context (ID only) is the same for every arm. Locality: audited L = mean_b sum_k w~_k relu(|y_k - y| -
0.1 sigma_y)^2 over the top-K of the post-mask attention renormalised within K; legacy = the unchanged
`reg_locality_reg_loss` (= audited / sigma_y^2); sigma_y = 1.4826 MAD(y_train), clamped at 1e-6, flagged when MAD = 0;
lambda fixed from epoch 1; the early-stopping criterion is MSE + lambda L (plain MSE recorded next to it). Bias
penalty: plain lambda mean(b^2), centred lambda mean((b - mean b)^2), outside the validation criterion; Adam weight
decay 1e-5 unchanged. The mask K lives in the arm's spec (CoreConfig keeps pre_topk_mask false). log_space with any
entmax normaliser is refused.

## 3. Arms

C = the control winner at tau_ac. ALL = glocal_fix + independent init + softmax + no mask + id_or_distance + log_space
(classification) + centred penalty at lambda_b(task) + audited locality at lambda_loc(task) (regression), at tau_acft.
The lambdas are selected in the control context and reused unchanged in ALL (declared). Refit budget 300 / 40, torch
threads 1, the control's dataset entry and splits (configs copied verbatim by `tools/t1_audit_ablate.py configs`).

**Pilot** (`audit_ablate_pilot_20261208_r760`): seed 20, 30 epochs (patience 30), validation only; the test rows are
never given to the model. Pilot tasks by a fixed rule on the dev-seed-20 training size N (written to
`pilot_plan.json` before the pilot runs): per task type the largest and the smallest N (bias, 4 tasks), plus the
regression task with the median N (locality: largest, smallest, median regression N, 3 tasks); ties by task name, the
lower median for an even count. bias: lambda in {1e-2, 1e-1, 1, 10, 100} (20 units); locality: lambda in {1e-2, 1e-1,
1, 10} (12 units). Units at `runs/t1/<pilot study>/<task>/<family>/pilot/<candidate>/s20`.

**Phase 1** (configs need only the pilot grid):

| family | definition | role | tasks | new units |
|---|---|---|---|---|
| nnknn_aa_idd | C + loo id_or_distance | add-one P5 | 29 | 87 |
| nnknn_aa_dloo | C + loo distance only | reverse P5 (vs idd) | 10 mlp | 30 |
| nnknn_aa_entx | C + entmax15_exact (floored loss) | reverse P1 | 29 | 87 |
| nnknn_aa_msk | C + pre-top-k K = 10 | reverse P2 | 29 | 87 |
| nnknn_aa_gid | acg + identical init | reverse P4b (vs acg) | 21 S = 4 | 63 |
| nnknn_aa_bc | C + centred penalty, lambda_b from the pilot grid | add-one P8 + selection | 29 x 11 | 319 |
| nnknn_aa_la | C + audited locality, lambda_loc from the pilot grid | add-one P6 + selection | 15 x 11 | 165 |

**Phase 2** (configs from the phase-1 selections, `selection: fixed`):

| family | definition | role | tasks | new units |
|---|---|---|---|---|
| nnknn_aa_bp | C + plain penalty at lambda_b(task) | form P8 (bp vs bc) | 29 | 87 |
| nnknn_aa_ll | C + legacy locality at lambda_loc(task) | form P6 on flagged tasks (MAD = 0 or abs(ln sigma_y^2) > ln 4; at most 5, MAD = 0 first, then the largest abs(ln sigma_y^2)) | <= 5 | <= 15 |
| nnknn_aa_all | ALL | full combination | 29 | 87 |
| nnknn_aa_all_g | ALL with leaky weighting (tau_acft kept) | leave-one-out P4a | 29 | 87 |
| nnknn_aa_all_tac | ALL at tau_ac | leave-one-out P11 | 29 | 87 |
| nnknn_aa_all_i | ALL with loo id | leave-one-out P5 | 29 | 87 |
| nnknn_aa_all_b | ALL without the penalty | leave-one-out P8 (classification cells = acft, reused) | 15 regression | 45 |
| nnknn_aa_all_c | ALL without locality | leave-one-out P6 | 15 regression | 45 |
| nnknn_aa_all_m | ALL + mask K = 10 | leave-one-out of P2 | 29 | 87 |

sigma_y for the ll flag is the median over the two development splits (seeds 20, 21) of 1.4826 MAD of the training
targets (MAD = 0 flagged if either split has it), computed from the data without training and written to
`selected.json`; like every other selection, the ll task choice never looks at an evaluation split.

Pair RF (adapter only, `tools/t1_insert_clean.adapter_arm` unchanged: K = 10, Heuzi's local pair RF leaf 5 / 20,
res/ren chosen on validation, test once) on every new evaluation unit and on the reused acg units. A reloaded unit must
reproduce its recorded test error (1e-9 classification, 1e-5 relative regression) and the context's retrieval error
must equal the unit's. Phase 3 (entmax15_core as it was, ALL + entmax15_exact, mskl, all_l, identical-init variants,
scale-matched acg, glocal_fix with a per-case scale, ALL at 600 / 60) is optional and runs only if asked.

Not trained, with the evidence used instead: P3 (selection rule; unit test 11), P9 (T1 already flattens targets; unit
test 9), P10 (sync.py already runs the adapter phase in eval mode with explicit IDs; unit test 10), P12 (diagnostics on
every unit), P13 (not on the T1 path; the core bugs cannot be fixed here because nnknn_model.py is shared with Table 1).

## 4. Selection rules (development seeds 20 and 21, validation only, never the evaluation seeds)

**Pilot rule** (fixed before the pilot runs; `tools/t1_audit_ablate.py pilot-summary`):
1. Per pilot unit, r(lambda) = median over epochs 1-30 of ||grad_reg|| / ||grad_task|| (first batch of each epoch,
   `autograd.grad`); bias on the case-bias group, locality on all parameters.
2. Median of r(lambda) over the pilot tasks.
3. The grid is three consecutive decades starting at the smallest lambda with median r >= 0.01 (ratios about 0.01-1).
4. If no pilot lambda reaches 0.01, the range is extended by one decade upward and the pilot is repeated once
   (`jobs --phase pilot --extend`, `pilot-summary --extend`); if that also fails, we stop and ask.

**Lambda selection:** the grid's own screen and refit on seeds 20 / 21. Screens at the full budget (300 / 40) with
`finalists: 1`, so all three candidates are compared at the full budget on both dev seeds; the grid then refits the
single finalist (2 units per task), a declared redundancy of `t1_grid_search.py`. Ranking by `validation_error`
(standardised RMSE or 1 - accuracy). 0 is not in the grid.

**Temperature:** never re-selected here. Leaky arms use tau_ac; ALL and its leave-one-outs use tau_acft, except
all_tac. K = 10.

**Checkpoint:** the best epoch is chosen on the arm's early-stopping criterion (MSE + lambda L when locality is on).
For la, ll and all_c the summary also reports the best plain validation MSE read from the history (the audit asks for
"the same selection objective"; both rules are reported, only the first one has test numbers).

## 5. Comparisons and Holm families

Every comparison uses `tools/t1_pair_gate.compare` on the 3-seed means of A against B: W/T/L (classification ties
exact on wrong counts, regression abs(d) <= 1e-9), GMR of A / B with a 0.5/n classification offset (GMR > 1 = A is
worse), two-sided Wilcoxon on the per-task mean log ratios. Pipelines `ret` (retrieval only) and `rf` (+ pair RF);
`gain` (rf vs ret) is reference only. Scopes: Holm-corrected all, classification, regression, legacy, transfer,
no_zebra, repr_raw (19), S4 (21); descriptive only S1 (8) and repr_mlp (10). A scope or comparison with n < 10 tasks
is never Holm-corrected; dloo vs idd (its own scope is repr_mlp, n = 10) is reported descriptively in every scope.
Holm within (family, scope, pipeline).

| family | comparisons (A vs B) | the audited choice helps when |
|---|---|---|
| H1 add-one vs ac | acg*, acl*, idd, bc, la (A has the fix) | GMR < 1 |
| H2 reverse | entx vs ac; msk vs ac; dloo vs idd (mlp tasks); gid vs acg (S4) (A lacks the audited choice) | GMR > 1 |
| H3 leave-one-out vs ALL | all_g, all_tac, all_i, all_b (regression), all_c, all_m (A = ALL minus one fix) | GMR > 1 |
| H4 form at the same coefficient | bp vs bc (A = plain); ll vs la (flagged tasks, descriptive if n < 10) | GMR > 1 |
| H5 headline | all vs ac; all vs acft (classification cells also stand for all_b) | GMR < 1 |

\* recomputed on the existing units and labelled as such.

Holm p < 0.05 in the stated direction means the audited choice helps; in the other direction, that it hurts; anything
else is reported as "no detectable difference". With 3 seeds every result is exploratory.

Reference rows (uncorrected): acr vs ac; acf vs acft (the tau effect given the fixes, beside all_tac vs all); acf vs
acg (P5 in the glocal context; on classification P5 + log-space); the interaction contrasts log(all_g/all) -
log(ac/acg), log(all_i/all) - log(ac/idd), log(all_m/all) - log(msk/ac) (Wilcoxon on per-task differences); every
glocal comparison on S1 and S4 separately (S4: initial W mean about 0.5 vs 1; S1: glocal_fix removes the per-case
scale); the dev-seed lambda curves and the pilot ratios (descriptive).

## 6. Outputs and job plan

`summarize` reads runs/ only and writes `results/t1/audit_ablate_20261208_r760/`: `ablation_matrix.csv` / `.md`,
`comparisons.csv`, `per_task.csv`, `diagnostics.csv` (per arm) and `diagnostics_units.csv`, `selected.csv`,
`pilot.csv`, `lambda_curves.csv`, `interactions.csv`, `completeness.csv`, one block per audit point in
`audit_points/<point>.md` (table of that point's comparisons, its diagnostics, and an empty "Conclusion:" line to be
written by a person), `audit_points/ALL-headline.md`, and `audit_append.md`, which is appended to the technical audit
on branch main as its own commit. It exits 2 while a unit is missing (`--upto 1` expects the phase-1 arms only).

Launches are done by the experiment-runner agent or the human only. The r760 supervisor queue is append-only and has
no dependencies, so each step is its own job file, appended by hand after the previous one has finished:
`pilot` (7 lines), `pilot-summary` and `configs --phase 1` (commit `pilot_plan.json`, `lambda_grid.json` and the
configs), `1` (162 training lines), `rf1` (573 pair-RF lines: 486 on the phase-1 evaluation units, 87 on the reused
acg), `configs --phase 2` (commit `selected.json` and the configs), `2` (at most 209 training lines), `rf2` (at most
627 pair-RF lines, one per phase-2 evaluation unit), `summary`.

## 7. Risks

- **Selection noise:** per-task lambda selection on 2 dev seeds is noisy; the lambdas are selected in the control
  context and reused in ALL; tau_acft was selected without the penalty or locality.
- **Pilot grid:** 4 tasks and 1 seed; the grid could still be off on some tasks. The per-task ratio is reported.
- **Entmax:** entx uses the softmax-selected tau and the 2s/T convention, so its sparsity is untuned.
- **glocal confounds:** the S1 per-case scale loss and the S4 initial-scale mismatch.
- **Locality:** it changes checkpoint selection (both rules are reported). Legacy and audited differ only by
  1/sigma_y^2 outside the flagged tasks.
- **Expected ties:** idd, all_i and dloo may be mostly ties; that is expected (dloo equals idd exactly on raw tasks).
- **Statistics:** the Holm families are small, with 3 seeds.
- **Compute:** pair RF dominates it (about 150 CPU-h; training about 110-130 CPU-h; about 20 h wall at 14 single-thread
  jobs on r760, peak about 7 GB per job).
- **Unchanged pipelines:** F and the default T1 families keep the pre-audit behaviour.
- **records.py** has uncommitted edits by another author; only its committed API is used.
