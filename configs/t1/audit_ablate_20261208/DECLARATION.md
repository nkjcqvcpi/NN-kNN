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
scale-matched acg, glocal_fix with a per-case scale, ALL at 600 / 60) is optional and runs only if asked; the phase 3
that was run, the fair test of 2026-12-09, is section 8.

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

**Temperature:** never re-selected in phases 1 and 2 (phase 3 re-selects it, section 8). Leaky arms use tau_ac; ALL and its leave-one-outs use tau_acft, except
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

## 8. Phase 3: a fair test of the audited choices (declared 2026-12-09)

Status: exploratory, our choice, not a PI decision. Declared 2026-12-09 after phases 1 and 2 had finished and been
summarised, so it is not blind to their results; it was written in answer to a method review of those results (two
independent passes), not to chase a particular outcome. Same study (`audit_ablate_20261208_r760`), same 29 tasks,
evaluation seeds 50, 51, 52; every selection on development seeds 20 and 21 with validation data only; the test stream
is scored once, by the evaluation units. Nothing finished is retrained: every arm below is a new family.

**Why.** The review found that phases 1-2 did not give the audited choices a fair test:

- F1: no variant re-selected anything; every arm ran at the control's grid-winner settings (tau, lr, representation, S).
- F2: the softplus mean-one glocal form fixes the distance scale (every W row has mean 1), so it depends on tau more
  than the LeakyReLU form; acg and gid ran at tau_ac. Re-selecting tau alone is worth GMR about 1.065 (all_tac vs all;
  acf vs acft).
- F3: the 300 / 40 budget truncated 28-31 of 87 units of the glocal-fix arms against 13 of 87 for ac; ALL's regression
  deficit sits in the late-stopping tasks.
- F4: ALL reused lambda_b and lambda_loc selected in the leaky / tau_ac context, and the lambda grids excluded 0 and did
  not bracket the selections (bias picked an edge on 20 of 29 tasks, locality the lower edge on 7 of 15).
- F5: entx ran at the softmax tau and msk with a K that was never selected (both are reverse arms: softmax and no mask
  are the audited choices).
- F6: the optional phase-3 families of section 3 were never run. They stay declared and unrun, except `nnknn_aa_all_lb`,
  which phase 3 uses.

**Arms** (code `model/t1/audit_ablate.py`, configs and selections `tools/t1_audit_ablate.py configs --phase 3a|3b`):

| family | definition | budget | selection (dev seeds 20 / 21, validation) | answers |
|---|---|---|---|---|
| nnknn_aa_ac_lb | C (the control) | 600/60 | none (the winner) | F3 |
| nnknn_aa_acg_lb | acg | 600/60 | none (the winner) | F3 |
| nnknn_aa_all_lb | ALL at its phase-2 candidate (tau_acft, lambda_b, lambda_loc) | 600/60 | none | F3 |
| nnknn_aa_acg_t | acg | 300/40 | tau in {0.5, 1, 2, 4} x tau_ac | F2 |
| nnknn_aa_entx_t | C + entmax15_exact | 300/40 | tau in {0.5, 1, 2, 4} x tau_ac | F5 |
| nnknn_aa_msk_t | C + pre-top-k mask K | 300/40 | tau in {0.5, 1, 2, 4} x tau_ac jointly with K in {5, 10, 20} | F5 |
| nnknn_aa_all_t | ALL at the phase-2 lambdas | 600/60 | tau in {0.5, 1, 2, 4} x tau_ac plus tau_acft | F2, F1 |
| nnknn_aa_all_fin | ALL at all_t's tau (final arm) | 600/60 | lambda_case_bias in {0, 0.01, 0.1, 1, 10, 100}; regression jointly with lambda_expdist in {0, 0.001, 0.01, 0.1, 1} | F4, F1 |

The other keys of every candidate are the task's control winner (representation, S, lr_case, top_k 10 except msk_t).
all_t's grid adds tau_acft so that all_lb's candidate is one of its candidates. all_fin is the only family that accepts
lambda = 0; a zero lambda switches its term off (`bias_penalty_active` / `locality_active` false), so 0 is a real grid
value; the grids span five (locality) and six (bias) decades so that the selection can sit inside them. On
classification locality is inert, so all_fin's grid is lambda_case_bias alone (6 candidates; regression 30).

**Selection machinery.** The grid's own screen / refit / select in `tools/t1_grid_search.py` with the nnknn_acft
re-selection settings of `configs/t1/allcase_fix_20261206/<task>__acft.yaml`: every candidate screened at 60 / 15 on
dev seeds 20 and 21, 3 finalists refitted at the arm's budget on both dev seeds, the lowest mean validation error wins
(standardised RMSE or 1 - accuracy), then the winner is evaluated on 50, 51, 52 at the arm's budget. The bc / la
lambdas of phase 1 were screened at the full budget instead; phase 3 screens short because all_fin has 30 candidates
on regression (a full-budget screen would cost about 90 CPU-h on the largest task alone). The order is one coordinate
pass, declared: all_t selects tau at the phase-2 lambdas (stage A), then all_fin selects the lambdas inside ALL at
that tau (stage B; `configs --phase 3b` reads tau from the all_t evaluation units and writes `selected_p3.json`). tau is
not re-selected again after the lambdas. The control itself is not re-selected: ac at 300/40 and ac_lb at 600/60 are
the comparators.

**Comparisons** (same statistics as section 5; Holm within (family, scope, pipeline); scopes as section 5, and the
phase-3 block reports all, classification and regression side by side, ret and rf):

| family | comparisons (A vs B) | the audited choice helps when |
|---|---|---|
| H6 fair add-one | acg_t vs ac (P4a at its own tau); acg_lb vs ac_lb (P4a at 600/60) | GMR < 1 |
| H7 fair reverse | entx_t vs ac (P1, entmax at its own tau); msk_t vs ac (P2, K and tau selected) | GMR > 1 |
| H8 fair headline | all_lb vs ac_lb; all_fin vs ac_lb (final, same budget); all_fin vs ac (final against the control at 300/40) | GMR < 1 |

Reference rows (uncorrected): the budget alone (ac_lb vs ac, acg_lb vs acg, all_lb vs all), tau re-selection alone
(acg_t vs acg, entx_t vs entx, msk_t vs msk, all_t vs all_lb), lambda re-selection alone (all_fin vs all_t, all_fin vs
all_lb). The summary also lists what each grid selected per task (`selected_p3.csv`: tau as a multiple of tau_ac, K,
lambda and whether it is 0, an edge or interior) and how many units ran to the last epoch per arm.

**P7 (log-space class loss).** The floored and the log-space losses differ only on queries whose true-class mass is
positive and below 1e-6. When no recorded nnknn_aa_* classification unit had such a query, on any training epoch or
test query, the P7 rows read "untestable on these tasks (no recorded nnknn_aa_* classification unit has true-class
mass below the floor, ...)" instead of a difference / no-difference reading. The reused ac and acl units that P7
compares record no true-class mass, so the reading rests on the audit units (trained at the same winners) and says so.

**Pair RF.** Every phase-3 evaluation unit gets the same pair-RF adapter run as phases 1-2 (K = 10).

**Stages and units** (the r760 queue is append-only and has no dependencies; each stage is appended after the previous
one finished):

| stage | step | lines | trial units |
|---|---|---|---|
| A | `jobs --phase 3a` (configs committed) | 203 | ac_lb, acg_lb, all_lb 87 each; acg_t, entx_t 493 each (17 per task); msk_t 957 (33 per task); all_t 499 |
| B | `configs --phase 3b` on r760 (commit `selected_p3.json` and the p3c configs), then `jobs --phase 3b` and `jobs --phase rf3a` | 29 + 609 | all_fin 1329 (21 per classification task, 69 per regression task) |
| C | `jobs --phase rf3b` | 87 | |
| D | `jobs --phase summary3` (`summarize --upto 3`) | 1 | |

Stage B may run per task as each task's all_t evaluation units finish (`configs --phase 3b --tasks ...`, then `jobs --phase 3b --tasks ...`).
Each task's tau comes from its own all_t units either way, so per-task generation changes no selection, config or `selected_p3.json` entry.

**Risks.** Short screens (60 / 15) can rank late-starting candidates low; 3 finalists at the full budget soften it. One
coordinate pass (tau, then lambdas) can miss a joint optimum. The control is not re-selected at 600/60 either, so the
600/60 comparisons hold the control's own selection fixed as before. Phase 3 is declared after phase 1-2 results were
seen. With 3 seeds every result stays exploratory.

**Stage 3c: entx_tw, Entmax15 on a wider tau grid (declared 2026-12-10).** Status: exploratory, our choice, not a PI
decision; declared after the entx_t selections had been seen. Why: entx_t picked the upper edge of its grid, 4 x tau_ac,
on 22 of 29 tasks, so the grid {0.5, 1, 2, 4} x tau_ac does not bracket Entmax15's optimum and "entx_t vs ac" (GMR
0.969, no detectable difference) is still not a fair test of P1. One new family, `nnknn_aa_entx_tw`, identical to
`nnknn_aa_entx_t` (C + entmax15_exact, the control winner's other keys, 300/40, the same screen 60 / 15 on dev seeds 20
and 21, 3 finalists refitted at 300/40, validation only, evaluated on 50, 51, 52) except that tau ranges over
{2, 4, 8, 16, 32} x tau_ac. Configs `<task>__p3w.yaml` (29 tasks, committed files only: `configs --phase 3c`); jobs
`jobs --phase 3c` (29 lines, 551 trial units: 19 per task) then `jobs --phase rf3c` (87 pair-RF lines). Comparisons:
entx_tw vs ac joins H7 (fair reverse, helps if GMR > 1), so H7 has three rows per (scope, pipeline) and its Holm
correction now covers entx_t vs ac, msk_t vs ac and entx_tw vs ac; reference rows (uncorrected) entx_tw vs entx_t and
entx_tw vs entx. All are reported pooled and by task type, ret and rf. `selected_p3.csv` lists entx_tw's tau as a
multiple of tau_ac and flags it as the lower edge (2x), interior or upper edge (32x), and the phase-3 block counts
them; many selections at an edge would mean that this grid does not bracket the optimum either. Nothing finished is retrained; entx_t stays as
it is and is still reported.
