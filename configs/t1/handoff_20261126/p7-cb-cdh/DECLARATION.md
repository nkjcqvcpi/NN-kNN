# Pack p7: Heuzi's case-based CDH (two-tier NN-kNN) under our all-case protocol (declared by us, 2026-12-06)

Status: **exploratory, our choice, not a PI decision.** The method is the collaborator's (Heuzi's) case-based CDH,
`reports/CASE_BASED_CDH_DESIGN.md` and `reports/CASE_BASED_CDH_PILOT_2026-12-05.md` (his studies cb1-cb4, commit
28af2cb); the protocol around it is ours (pack p5, `../p5-pair-rf/DECLARATION.md`, and the reuse rules of pack p6,
`../p6-pair-gate/DECLARATION.md`). Every value his pilot leaves open, and every departure from it, is listed below. No
result of this pack is confirmatory.

Code: `tools/t1_allcase_cbcdh.py` (driver and `--mode summarize`), `model/t1/allcase_cbcdh.py` (anchor corrections,
the two modes, selection), `tests/test_t1_allcase_cbcdh.py`. His `model/t1/case_based_cdh.py` (`CaseBasedCDH`) and
the grid constants and `feature_scale` of `tools/t1_case_based_cdh_compare.py` are used unchanged. The pair-RF tool
(`tools/t1_allcase_pair_rf.py`) and the pair-gate check (`tools/t1_pair_gate.weights_of` / `check_recorded_topk`) are
only imported.

## Declaration

| item | value |
|---|---|
| study, experiment | suggested `handoff_cbcdh_r760`, `cbcdh_v1` |
| tasks, seeds, arms | as p5: the 29 tasks of `p1-allcase/allcaseF/`, seeds 50-52, arms `core` and `F`; arm F skipped on `regression__diabets` (p5's `NO_F`: its F is the frozen-core reuse arm). One job = one (task, seed), both arms. |
| first tier (frozen, never retrained) | the recorded p5 context unit `ctx_<arm>` of study `handoff_pairrf_r760` (`--pairrf-study`): K = 10 heaviest anchors per query, their raw all-case weights, the query's total weight, `p0_all` (all-case retrieval prediction), the renormalised top-K base `p0`, splits and core hash. Every anchor, weight and `p0_all` used is the recorded one. |
| recomputed first tier | Heuzi's pair bank and feature scale need the retrieval model itself, so the frozen model is loaded once from the source study `handoff_allcaseF_r760` (read only, one verified pass per source unit, as p6). Before anything else: same core hash and split digest as the context; training (leave-one-out), validation and test weights pass p6's float-noise check against the recorded top K (`1e-7 + 1e-4 |w|`, order and set); the recomputed feature representation, standardised with the context's statistics, equals the recorded `query_z` / `case_z` within `1e-4 + 1e-4 |z|`; the case labels are equal. The parity is recorded (record `retrieval_parity`). The recorded top-K weights are written into the recomputed val/test matrices (used only by the all-anchor diagnostic). |
| second tier | Heuzi's `CaseBasedCDH(model, metric="fixed", pair_neighbors=min(4, top_k)=4, random_pair_neighbors, seed=seed, feature_scale, context_weight)`, his cb3/cb4 "calibrated" protocol: the fixed-metric second NN-kNN, softmax over every eligible pair (`pre_topk_mask` off), no trained parameter. Pair bank: each training case's 4 heaviest leave-one-out neighbours as sources, plus every reverse pair, plus (bank option) 4 random partners per case (torch generator seeded with the seed), deduplicated. Keys: signed feature difference (destination minus source), times the feature scale, concatenated with the scaled midpoint times the context weight / 2 when the weight is > 0. Classification: one-hot differences, only pairs whose source class equals the anchor's class are eligible; an anchor without an eligible pair keeps its solution. |
| correction | as his `fixed_predictions`: double-precision Euclidean distance, cast to float32, softmax at temperature tau over the eligible bank, `Delta_a = votes @ (y_d - y_s)`. |
| grid (validation only) | his 36 combinations: random pairs {0, 4} x feature scale {standard (none), retrieval (his `feature_scale`: mean-one diagonal from the first tier's glocal weights, floor 0.05, square root)} x context weight {0, 1, 3} x tau {0.05, 0.15, 0.4}; x correction strength alpha {0, 0.25, 0.5, 0.75, 1}; x mode {res, ren} (ours, below): 360 points per unit. |
| anchors and modes (our choice; his pilot adapts every case) | Adapt the K = 10 recorded anchors only. `res`: `final = p0_all + alpha * sum_{a in topK} w_a Delta_a` with the raw all-case weights (classification: `w_a / total`), so alpha = 0 is retrieval exactly and cases outside the top K keep their solution (the p5 `res` analogue). `ren`: `final = sum_{topK} w~_a (y_a + alpha Delta_a)` with renormalised weights (the p5 `ren` analogue; alpha = 0 is the truncated top-K base, not retrieval). Classification: clamp at 0 and renormalise (a no-op: a corrected anchor is a mixture of destination one-hots). Both are his `torch.lerp(p0, final, alpha)` around the mode's base. |
| selection | his rule: lowest validation error, then validation task loss (log loss / MSE); remaining ties: first in grid order (bank order of his `product(BANKS, FEATURE_SCALES, CONTEXT_WEIGHTS)`, then tau, alpha, and `res` before `ren`). `cbcdh_cal` = the rule over all 360 points; `cbcdh_full` = the rule over the 72 points with alpha = 1 (his "full correction"). The selected point is re-predicted on validation and must reproduce its recorded error and loss exactly. |
| test | the selection record (and the 360 validation rows) is written before the test target is read; the context's test split has no target until then. Test scored once for `cbcdh_cal` and `cbcdh_full`; `retrieval` (`p0_all`) is recorded beside them. |
| recorded per unit (`<arm>_cb`) | rows `retrieval`, `cbcdh_full`, `cbcdh_cal`: test error (1 - accuracy / RMSE on the train-standardised target), task loss (log loss / MSE), n, integer wrong count (classification), helped / harmed vs `p0_all`; the selected bank (random pairs, scale, context weight), tau, alpha, mode, its validation error / loss, number of pairs; share of anchors with an empty eligible bank (validation and test); record `first_test_trace` (anchors: case id, raw and renormalised weight, Delta, number of eligible pairs, the 5 heaviest pairs with source / destination case id, vote and solution difference) and state `first_test_trace` (all votes of the 10 anchors over the bank and the bank's pair case ids); records `bank_parity` (local pairs of the bank without random pairs vs the pairs implied by the recorded train top 4: missing, extra, self pairs), `validation_candidates`, `selection`; state `test_predictions`. TensorBoard steps: best validation error so far and seconds per bank. |
| all-anchor diagnostic (`<arm>_cball`) | only where the task has at most 300 training rows (`ALL_ANCHOR_MAX_TRAIN`; expected: iris, wine, zebra, zebra_special, yacht, body_fat, diabets). Every training case is an anchor, weights = the recomputed all-case weights with the recorded top K written in, base `p0_all` (`res`; with all anchors `res` and `ren` coincide): his pilot's rule. Rows `cbcdh_all_anchors` (his grid of 180 points and calibrated selection on validation), `cbcdh_all_anchors_full` (alpha = 1) and `cbcdh_all_anchors_at_cal` (all anchors at the K-anchor unit's calibrated point, mode `res`: the truncation cost at a fixed point). Cost grows like n_val n^2: yacht (184 training rows) ~50 s per arm, ~3-4 min expected at 300 rows. |
| trained second-tier variants | none included. His cb3/cb4 calibrated protocol has no trained second tier (the trained `shared` / `independent` metrics are cb1/cb2, superseded by cb3 in his comparison); his closed-form `local_linear` regression variant (cb3/cb4) is not included either. |
| summary | `--mode summarize` reads only run units: this study's `<arm>_cb` / `<arm>_cball` and the recorded p5 units of `--pairrf-study` (`<arm>_eval`: the selected pair RF; `<arm>_deval`: the direct ExtraTrees control; `ctx_<arm>` controls: `F_post` = F with its own NN-CDH, for diabets the frozen-core reuse arm, as the p5 summary). The join requires the same core hash and split digest and the same retrieval-only test error (|d| <= 1e-12). Writes `results/t1/<study>/cbcdh_{summary.md, summary.json, rows.csv, means.csv, comparisons.csv}`: per arm and scope (all, classification, regression, legacy, transfer, all without the two Zebra tasks, classification without Zebra) mean error and loss per method; `cbcdh_cal` vs `retrieval`, `pair_rf`, `F_post`, `direct_et`: W/T/L on the 3-seed mean (classification ties exact on integer wrong counts, regression `|d| <= 1e-9`, as `tools/t1_paper_main_table.py`; the p6 `compare`), GMR (0.5/n offset for classification), two-sided Wilcoxon over per-task mean log ratios, Holm over these four within each (arm, scope); reference rows, uncorrected: `pair_rf` vs `retrieval`, `cbcdh_full` vs `retrieval`, `cbcdh_cal` vs `cbcdh_full`, all-anchor rows vs `retrieval` / `cbcdh_cal`. F wrong counts come from the recorded float32 accuracy times n (checked to be within 1e-3 of an integer). |
| threads | one torch thread, `OMP_NUM_THREADS=1`, deterministic algorithms. |

## Deviations from his pilot (and why)

1. **First tier.** His cb2-cb4 first tier was trained by him (all-case softmax, seeds 40-42, his splits); here it is
   our recorded all-case retrieval (`handoff_allcaseF_r760`, arms core and F, seeds 50-52), frozen, through the p5
   context. Reason: the matched comparison with pair RF and F.
2. **K = 10 anchors instead of every case.** His prediction adapts every eligible training case; on 3000-row tasks
   this is n_val x n anchor searches over a bank of ~16 n pairs (infeasible). The rest of the retrieval mass keeps its
   own solution (`res`) or is dropped (`ren`); the all-anchor unit measures the cost of the truncation where feasible.
3. **Mode as an extra grid axis** (`res` / `ren`), chosen on validation like p5; his pilot has no mode.
4. **No `local_linear` variant and no refitted NN-CDH / RF controls.** The controls are our recorded p5 pair RF,
   direct ExtraTrees and F's own NN-CDH (`F_post`), not his same-core refits.
5. **Selection tie order** beyond error and loss: grid order (his `min` over rows in grid order does the same).
6. **Recomputed first tier**: the pair bank and the features come from the source model recomputed on the job's host,
   accepted within float noise of the recorded context (p6's finding of 2026-12-01: contexts built on q-lab / xps8960
   differ in the last bits on r760). The bank's local pairs are compared with those implied by the recorded top 4 and
   the difference is recorded (`bank_parity`), not enforced (ties at rank 4/5 could flip across hosts).

## Cost (measured on accel, one thread, synthetic regression task, 3000 training rows, 1000 val / 1000 test, 32 features)

| step | time |
|---|---|
| first tier (context-equivalent rebuild and parity) | ~9 s (plus the source-unit read, minutes on the multi-GB transfer tasks) |
| one bank without random pairs (20k pairs, context weight 1): validation grid / one test prediction | 29 s / 10 s |
| one bank with random pairs (44k pairs): validation grid / one test prediction | 80 s / 24 s |
| unit `<arm>_cb` (12 banks, 2 test predictions) | ~11-12 min CPU, peak RSS ~1.3 GB |

The softmax over (n_val x K) x pairs x 3 temperatures dominates (exp at ~40 M/s on one thread), then the distances;
random-pair banks cost ~2.7x the local ones. Classification is cheaper (the softmax runs per anchor class over the
eligible pairs only). One job (two arms) of a 3000-row task: ~25 min.

## Units

`runs/t1/<study>/cbcdh_v1/<dataset>/{<arm>_cb, <arm>_cball}/s<seed>`. A complete unit is reused (a rerun neither loads
the source model nor builds a bank); an interrupted `<arm>_cb` resumes after its last finished bank (checkpoint after
every bank); an interrupted `<arm>_cball` is computed again (deterministic; it has no checkpoint).

Resume of `<arm>_cb` (fixed 2026-12-06 after review; test `test_interrupted_k_anchor_unit_resumes`): a resumed session
re-reads the source unit, recomputes the first tier and rebuilds all 12 banks (the selected bank is needed for the test
predictions; only the validation grids of finished banks are skipped). The records `retrieval_parity` and `bank_parity`
are written once, by the first session, before its first checkpoint; a resumed session does not log them again (the
first version did and every rerun of an interrupted unit failed with `TrackingError: ... already logged`). Records
logged after the last checkpoint are discarded by tracking on resume, so `validation_candidates` and `selection` are
written once, by the session that completes the unit. A session interrupted during bank 0 (before any checkpoint)
starts again from scratch. The resumed unit's selection and test rows equal those of an uninterrupted run (tested).

## Run and summary

```
tools/t1_allcase_cbcdh.py --study handoff_cbcdh_r760 --tasks <task> --seeds <seed> --arms core F
tools/t1_allcase_cbcdh.py --study handoff_cbcdh_r760 --mode summarize      # reads runs/ only -> results/t1/<study>/
```

The job needs the task's `handoff_pairrf_r760` units (`--pairrf-runs` if not under the output run root) and its
`handoff_allcaseF_r760` source units (`--source-runs`).

## Known limits

- Validation chooses among 360 points on small validation splits (iris: 30 rows); the calibrated choice is noisy and
  validation numbers are optimistic. Test is used once.
- Seeds 50-52 alias the development-seed test folds on the 13 TabArena tasks, and wine/car have duplicate rows (as p5).
- His cb3/cb4 numbers (seeds 40-42, his first tier) cannot be recomputed here and are not comparable row by row.

## Reading the summary (review notes, 2026-12-06)

- **Missing units.** The summary's `missing` list counts only missing cbcdh units. A missing p5 `<arm>_eval` /
  `<arm>_deval` unit or a missing F control (`F_post`) is dropped silently: `compare` skips that task for that
  comparison, so the four comparisons of one Holm family can cover different task sets. Read the `tasks` column of
  each comparison; before reporting, require 29 tasks in every comparison of arm
  core and 28 in every comparison of arm F (arm F is skipped on `regression__diabets`, p5's `NO_F`).
- **Means.** The mean rows average over whichever rows exist per method. If a control is missing for some task, the
  means of different methods are not over the same tasks; compare means only when the task counts agree.
- **GMR / Wilcoxon.** A regression task with test error 0 on either side has an undefined log ratio and drops out of
  GMR and Wilcoxon but still counts in W/T/L (the p6 `compare` behaviour). Classification uses the 0.5/n offset, so no
  classification task drops out.
- **`cbcdh_all_anchors_at_cal` rows** carry the K-anchor unit's `val_error` / `val_task_loss` in their selection
  columns (from the K-anchor selected point), not a validation score of the all-anchor point. All-anchor rows record
  `K = n_train`.
- **All-anchor base.** The all-anchor `res` base uses the recomputed weights outside the recorded top K and a
  recomputed total; it is retrieval (`p0_all`) exactly only at alpha 0. It is a
  diagnostic only and never enters a comparison of the Holm family.
- **Fairness on validation.** `cbcdh_cal` cannot do worse than retrieval on validation, because the `res` / alpha 0
  point (retrieval exactly) is in its grid. Pair RF also selects on validation, so both are equally favoured on
  validation; the test comparison is fair.
- **`pre_topk_mask`.** `CaseBasedCDH` sets `pre_topk_mask=False` in the shared retrieval model's config (his code,
  unchanged). Harmless here: the first tier is computed and checked before any bank is built, and the source is
  all-case.
- **Cost on wide tasks.** The time and memory figures above are for low-dimensional features (32 in the synthetic
  timing). TabArena tasks with many features enlarge the doubled-dimension keys (context weight > 0) about linearly;
  measure the first 3000-row TabArena job before planning the queue.
- **Path budget.** Longest event path: 156 characters under `/srv/cyclone/workspace/NN-KNN/runs` and 148 under
  `/mnt/largedata/NN-KNN/runs` (`regression__student_performance/core_cball`), limit 240.
