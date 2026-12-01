# Pack p5: retrieved-pairs Random Forest adapter on the all-case protocol (declared by us, 2026-12-01)

Status: **exploratory, our choice, not a PI decision.** Whether a non-neural reuse stage belongs in the paper is open
(owner/PI). Nothing below replaces a PI decision, and no result of this pack is confirmatory.

Code: `tools/t1_allcase_pair_rf.py` (driver), `model/t1/allcase_pair_adapter.py` (context and the two modes),
`tests/test_t1_allcase_pair_rf.py`. The forest, the training pairs, pair prediction, metrics and the direct-tree control
are Heuzi's functions, imported unchanged (`model/t1/pairwise_training.fit_forest`,
`model/t1/alternative_adaptation.retrieved_pairs`/`point_predict`, `model/t1/alternative_training.fit_point_forests`,
`model/t1/pairwise_adaptation.forest_pair_predict`/`classification_from_affinity`/`metrics`, the candidate grids of
`tools/t1_pair_random_forest.py` and `tools/t1_alternative_redesign.py`).

## Declaration

| item | value |
|---|---|
| study, experiment | `handoff_pairrf_r760`, `pairrf_v1` |
| tasks, seeds | the 29 tasks of `p1-allcase/allcaseF/` (QSAR 363697 excluded as there), seeds 50, 51, 52 |
| source units | study `handoff_allcaseF_r760`, read only, never retrained: `_core__tuned` (arm core), `tuned__F` (arm F), and for the controls the rows of `tuned__retrieval_only`, the frozen-core reuse arm (`tuned__aggregate_regression_combined` / `tuned__nominal_residual_scores_combined`) and `tuned__F` |
| arms | `core` (primary; Heuzi's setting: frozen pretrained retrieval, sequential) and `F` (secondary; F's jointly trained retrieval, the RF replaces F's NN-CDH output). Arm F is skipped on `regression__diabets`, whose F is the frozen-core reuse arm (same retrieval as arm core). |
| retrieval | the recorded all-case weights, recomputed from the recorded weights (`pre_topk_mask: false`, softmax over all training cases); training queries are leave-one-out by case id. A context unit stores it after checking that the recomputed retrieval reproduces the recorded validation and test `*_pre` metrics of the source row (atol 2e-6, rtol 1e-5) and that the splits equal the split indices in the source manifest. |
| K | 10 = the core's `top_k` on all 29 tasks (inert for the all-case core's own prediction). Our choice. |
| training pairs | Heuzi's ar2/ar3 retrieved-only pairs: for every training row its top-K cases with weights renormalised per query (equal query mass), both directions at half weight. Regression target `y_q - y_c` (train-standardised), classification `1[same class]`. |
| forest | Heuzi's ar3 `local_pair_random_forest`, unchanged: RandomForest, 64 trees grown 16 at a time (resumable), depth 12, max_features 0.7, bootstrap, `random_state = seed`, `n_jobs = 1`; candidates `min_samples_leaf` 5 (`l0`) and 20 (`l1`). |
| all-case rule (our choice) | Two modes from the same forest. `res`: `final = p0_all + sum_{i in topK} w_i (a_i - s_i)` with the raw all-case weights; cases outside the top K keep their own solution, so a forest that changes nothing reproduces retrieval exactly. `ren`: Heuzi's rule unchanged on the renormalised top K, `final = sum_{topK} w~_i a_i` (it also changes the base retrieval when the top K hold little mass, e.g. yacht ~0.4). Regression `a_i - s_i = delta_i` (antisymmetric), classification `a_i` = Heuzi's per-case distribution (prior redistribution), `s_i` = one-hot. Under masked top-K retrieval both modes equal Heuzi's rule. |
| selection | on validation only, over the 4 (leaf, mode) pairs: lowest validation error, then validation task loss (MSE / log loss), then candidate id, then `res` before `ren`. |
| test | scored once, for the selected (leaf, mode), after the selection record is written; the eval unit re-checks that the selected candidate's validation predictions reproduce bit-exactly and that test inference is deterministic. |
| direct-tree control | Heuzi's ar2 `direct_trees` (`fit_point_forests`): ExtraTrees (not RF: as in his ar2 control) on the same frozen, train-standardised query representation, predicting the label directly, no cases; 64 trees, depth 12, max_features 0.7, leaf 1/5/20 chosen on validation (error, task loss, id); test once. On raw-representation tasks it is the same model for both arms. |
| controls read from recorded rows | retrieval-only (`tuned__retrieval_only` pre), the frozen-core NN-CDH reuse arm (post), F post and F pre (for diabets: the reuse arm, as its F). The context units keep these rows (record `controls`: ctx_core retrieval-only and reuse, ctx_F F), so the summary reads only this study's units and never parses a source unit. The summary also reports the top-K renormalised base (`ren_base_test_error`), so a `ren` gain can be split into re-weighting and forest. |
| parity check and test labels | The context unit compares the recomputed all-case retrieval with the recorded `*_pre` row on validation AND test before any candidate is fitted. This reads the test labels of the frozen, already recorded base retrieval only (a fixed check of the source unit, the same number the source row already holds); no choice of this pack reads it. The adapter's own test predictions are made only in the eval units, after their selection record. |
| reading source units | One verified pass per source unit (`tracking.load_run`), with a reader that checks each event record's header CRC but not its payload CRC (TensorBoard's pure-Python CRC32C reads about 3 MB/s). Integrity still rests on the unit's `result_digest` (sha256 over every data record, compared with `_run/complete`) and on each state file's sha256. A recorded context unit is found from the source event-file headers alone (no pass). |
| threads | one torch thread, sklearn `n_jobs = 1`, `OMP_NUM_THREADS=1` (set by the driver when unset). |

## Units

`runs/t1/handoff_pairrf_r760/pairrf_v1/<dataset>/{ctx_<arm>, <arm>_l0, <arm>_l1, <arm>_eval, <arm>_d0, <arm>_d1, <arm>_d2, <arm>_deval}/s<seed>`
(`_K<K>` appended to the unit names when `--K` is not 10, e.g. a K=32 sensitivity run). A complete unit is reused, an
interrupted forest resumes from its last 16-tree step.

## Run and summary

```
tools/t1_allcase_pair_rf.py --study handoff_pairrf_r760 --tasks <task> --seeds <seed> --arms core F
tools/t1_allcase_pair_rf.py --study handoff_pairrf_r760 --mode summarize      # reads runs/ only -> results/t1/handoff_pairrf_r760/
```

The job must run on a host whose run root holds the task's `handoff_allcaseF_r760` units (q-lab: digits,
student_performance, 363614, 363625, 363626, 363675; xps8960: airfoil, balance, breast_cancer, energy_efficiency;
r760: the rest). `--source-runs <root>` reads the source study from another run root (used for the accel smoke only).

## Known limits

- Seeds 50-52 alias the development-seed test folds on the 13 TabArena tasks, and wine/car have duplicate rows
  (validity notes of the 2026-11-30 status report apply unchanged).
- The parity tolerance assumes the retrieval is recomputed on the host that trained the unit (low-bit differences
  across CPU families are possible); every job is placed on the host that holds, and trained, its source units.
- Heuzi's own ar3 numbers were obtained under masked top-K retrieval on seeds 40-42 and cannot be recomputed here.
