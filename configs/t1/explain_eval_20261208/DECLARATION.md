# explain_eval_20261208: interpretability evidence for the final prediction (all-case retrieval + pair-RF adapter)

Status: **exploratory, our choice, not a PI decision.** Every choice below is ours. Declared 2026-12-08 before the
tool was run on any recorded unit.

Code: `tools/t1_explain_eval.py` (analysis, report, job lists); tests `tests/test_t1_explain_eval.py`. Shared core files
(`model/nnknn_model.py`, `model/common/core.py`), `tools/t1_run.py` and Table 1 code are not used or touched.
**Nothing is trained, fitted or written under runs/**: the tool reads recorded units and writes
`results/t1/explain_eval_20261208/` only.

    python tools/t1_explain_eval.py run --tasks <task> ...   # one file per task: units/<task>.json (3 seeds, 2 cores)
    python tools/t1_explain_eval.py report                   # after all tasks: report.md, *.csv, summary.json

## Question

Is the explanation of the paper model (retrieved cases with attention, then the pair random-forest adapter on the 10
highest-attention cases) faithful to what the final prediction computes, how large is it, is it stable, what decides
attention, and does the audit-fixed core (`nnknn_acft`) behave better than the control (`nnknn_ac`) on these counts?

## Sources (read only; one run root, `--runs` or `$NNKNN_RUNS`)

| item | unit |
|---|---|
| ac core | `allcase_fix_20261206_r760/<task>/nnknn_ac/evaluation/<cid>/s<seed>` (`tools/t1_fix_pairrf.ac_source`) |
| acft core | the one complete `nnknn_acft` evaluation unit of the task's tau grid (`tools/t1_fix_pairrf.acft_source`) |
| ac adapter | `insert_clean_20261207_r760/insclean_v1/<task>/{ctx_full, full_l0, full_l1, full_eval}/s<seed>` |
| acft adapter | `fix_pairrf_20261207_r760/insclean_v1/<task>/{ctx_acft, acft_l0, acft_l1, acft_eval}/s<seed>` |

Checks before any number is used (a failure leaves no output for the task; the job exits 2): the rebuilt split
(`tools/t1_insert_clean.load_data`) equals the recorded split digest of each trial; each core reproduces its recorded
test metric (classification exactly, regression 1e-5 relative; `tools/t1_fix_pairrf.model_loader`); each adapter context
was built from that very core unit and each eval unit from that context; the selected forest applied to the recorded
context reproduces the eval unit's recorded test predictions within 1e-5 and its recorded test error; and this tool's
own float64 path, which every number of sections 1, 2 and 4 uses (attention softmax(z / tau) recomputed from the scores,
anchors from the stable score order, adapter output from the forest values), reproduces the model's own all-case
retrieval predictions within 1e-5 and the recorded adapter test predictions within 1e-3 (classification probabilities:
absolute; regression: relative to max(1, max |yhat|)), on the whole test split and again for the deletion study's
no-deletion predictions on its query subset (fatal checks). Classification queries whose argmax differs between the two
paths (near-ties within the tolerance) are counted and reported, not fatal. The all-case (k = all) rows use this tool's
float64 path, like every truncated k, so that float32 rounding of the recorded predictions does not count as a win or
loss; the recorded all-case errors are kept next to them (`*_all_recorded`) and their maximum difference is reported.
The adapter bound was raised from 1e-4 to 1e-3 on 2026-12-08 after one unit (363693 seed 51) differed by 2.9e-4 from float32/float64 arithmetic; no result was read before the change.

## Definitions

* Attention order: score z = b - d (learned distance, the model's own `retrieve`) descending, ties by case index.
  Attention under a reduced case base = softmax(z / tau) over the remaining cases (float64), which is what
  `insert_clean.without_cases` (compact case base) gives; tested equal.
* Adapter on a reduced case base: anchors = the first K = 10 remaining cases of the attention order, their forest values
  from the unchanged selected forest, the recorded context's feature scaling, class prior and selected mode
  (`insert_clean.extend_context` + `allcase_pair_adapter.predict_modes`; tested equal). Under truncation to k < 10 cases
  the anchors are the k kept cases (extend_context would take min(10, k - 1): its K excludes a leave-one-out self case
  that test queries do not have; declared deviation).
* (1) Truncation: k in 1, 2, 3, 5, 10, 20, 50, 100, all, whole test split. Pooled vs k = all: W/T/L (classification exact
  on integer wrong counts, regression |d| <= 1e-9), GMR with the 0.5/n classification offset, two-sided Wilcoxon over
  per-task mean log ratios (`tools/t1_pair_gate.compare`), Holm over the 8 k per (core, pipeline, scope). Explanation
  size: first grid k within 1% / 5% relative of the all-case error, and the first k from which all larger k stay within
  (classification on summed wrong counts, <= floor((1 + r) x all-case)). The explanation size and the truncation W/T/L are descriptions measured on the
  test split; nothing is selected from them, and the paper must not present any k as a chosen or tuned value. mass50 / mass90 = cases holding 50% / 90% of the
  attention (model/t1/faithfulness.explanation_size rule).
* (2) Deletion: m in 1, 5, 10; top-m vs m random (10 draws, `model/t1/faithfulness.random_orders(seed = split seed)`,
  nested in m as F1) vs the m lowest-attention cases vs the m nearest cases by learned distance (the model's own
  distance d of score z = b - d, ties by case index; F1's learned-distance comparator). Queries: all, or 2000 sorted rows of
  `default_rng([seed, 20261130])` when the test split is larger (the F1 subset rule). Change per query: classification
  p_c0(full) - p_c0(deleted), c0 = the pipeline's own full-case argmax (signed, F1 comprehensiveness) and flip rate;
  regression |delta yhat| in train-standardised units. Faithful = top-m deletion changes the prediction more than the
  comparator: per query d = change(top) - change(comparator); per task the mean over seeds of the per-seed mean d, win
  d > 0.005, tie |d| <= 0.005, loss d < -0.005 (the F1 tie, `tools/t1_faithfulness.py` TIE; a strict |d| <= 1e-9 variant
  is also written; the 0.005 tie is applied to standardised regression |delta yhat| as well, which is the F1 tie, not
  the protocol's error tie), effect size d_z = mean / sd of d over the pooled queries (0 when every d is 0); pooled:
  two-sided Wilcoxon over per-task mean d within the classification / regression scopes and over per-task d_z in the
  mixed scopes ("all", legacy, transfer, no_zebra: probability drops and |delta yhat| are different units, so the
  signed-rank test is run on the scale-free d_z; `pooled_stat` in faith_cmp.csv), Holm over the 9 tests (3 m x 3
  comparators) of each (core, pipeline, scope).
  Reading: for the retrieval-only pipeline, top-m vs random and vs lowest-attention is close to automatic (its
  prediction is the attention-weighted mean, so removing the heaviest cases removes the most weight); it is a sanity
  check, not evidence of a faithful explanation. The informative comparisons are the retrieval + pair-RF pipeline and
  top-m vs the m nearest cases by learned distance (which also connects to section 4). Scopes: all, classification,
  regression, legacy, transfer, no_zebra (`tools/t1_fix_pairrf.scopes_of`).
  Differences from F1 (`tools/t1_faithfulness.py`, weekly 2026-12-01 section 6): F1 scored the handoff all-case F units
  (retrieval only) with comparators learned-distance, Euclidean and random rankings and also sufficiency / AOPC; here the
  models are the paper's cores ac / acft, the final prediction with the adapter is scored as well, the comparators are
  random, lowest-attention and learned distance (no Euclidean), deletion sizes 1 / 5 / 10 only, and the adapter's anchors are re-chosen after deletion.
* (3) Stability on the deletion subset: ac vs acft of one seed: Jaccard@1/5/10 of the top cases, Spearman of the scores
  over all cases per query (scores, not float32 attention, so underflowed weights do not tie). Across seeds per core:
  splits are seeded (make_splits), so test rows differ by seed; the analysis uses the dataset rows in both seeds' test
  splits (`test_identical` reports pairs whose test rows are equal; 0 common rows: "not computable"), a
  `default_rng([20261208, a, b])` subset of 2000 when larger; raw Jaccard on the dataset-row ids of each seed's own top-k
  (cases in only one training set count as disagreement), common-case Jaccard and Spearman restricted to the cases in
  both training sets.
* (4) Bias vs distance: nearest set = cases at learned distance <= min + 1e-12; "not nearest" = top-1 attention case
  outside it; "incl. ties" also counts queries whose nearest set has several cases (the bias decides among them).
  Margins: bias(top-1) - bias(nn) and d(top-1) - d(nn), nn = the best-scoring case of the nearest set, mean over the
  not-nearest queries. All test queries.
* (5) Geometry: D[i, j] = sqrt(relu(sum_d W_jd (c_id - c_jd)^2)) with the family's own effective weights
  (`allcase_fix.effective_weights`; the row / column convention of `model.common.geometry.case_case_distance`, which
  tools/t1_small_checks.py kcenter uses, but computed through allcase_fix so that acft uses its glocal_fix weights);
  asymmetry max / median / mean |D - D^T| over off-diagonal pairs divided by the median off-diagonal D; clipped = the
  squared sum < 0 between distinct non-duplicate cases; zero = D exactly 0 between them; triangle violations
  D[i,k] > D[i,j] + D[j,k] + 1e-6 median D on 200000 triples of `default_rng([seed, 20261209])`.

## Jobs and estimates

`tools/t1_explain_eval.py jobs --groups G --out-dir <dir>` writes `jobs_1.jsonl` (one job per task group, longest-first
balancing on the estimate) and `jobs_2.jsonl` (the report; run after every job of phase 1). The estimate per task is a
formula over the seed-50 shapes (`tools/t1_small_checks.SHAPES`) and the representation, calibrated by timing this tool
on accel with synthetic models of the largest shapes, then scaled by 0.4 (`R760_FACTOR`) for r760 (earlier accel-based estimates ran
3-10x too high); the job's est_seconds is 1.5x the formula. mem_gb is the formula's peak, at least 3 GB per run job (three seeds'
models, splits, contexts and forests are held at once). One torch / BLAS thread per job.
