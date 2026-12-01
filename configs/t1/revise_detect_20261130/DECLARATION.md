# R0: mislabel detection on the recorded synthetic revision-stress cores (declared by us, night 2026-11-30)

Status: **exploratory, our choice, not a PI decision.** No model is trained. Code: `tools/t1_revise_detect.py synthetic`,
tests `tests/test_t1_revise_detect.py`. Output: `results/t1/revise_detect_20261130/synthetic/{units.csv, tables.md}`.

## Declaration

| item | value (our choice unless marked otherwise) |
|---|---|
| units | `runs/t1/{handoff_allcaseplan_r760, plan_full_r760}/revision_stress__classification/<set>/_core/s{30,31,32}`, the 7 synthetic sets: 42 recorded cores. |
| data | `make_splits` with the split and dataset of the core unit's own recorded config; the core's labels must equal the rebuilt (corrupted) `y_train`. |
| B, Q, random | exactly `model.t1.revise.flag_ranking` after the audit of `Runner.run_revise`, random drawn from `default_rng(seed)` in the config's method order. Their precision at the recorded budgets is cross-checked against every recorded condition unit (`precision_at_budget`); any mismatch fails the run. |
| self_confidence | p(given label) of the core's train-LOO retrieval prediction; lowest first. |
| knn_shapley | Jia et al. 2019 closed form (`model.t1.baselines.knn_shapley`) on the learned scores, K = the core's top_k, reference = train-LOO queries with their (noisy) labels. |
| knn_shapley_val, loo_value_val | the same with the clean validation split as reference (Jia et al. use clean validation data; recorded beside the train-LOO versions). |
| loo_value | `ActivationEngine.removal_values(full, "nll")` = mean over reference queries of L(S without c) - L(S); lowest (most negative = most harmful) first. |
| knn_shapley_raw | KNN-Shapley over raw Euclidean distance in the model input space, K = 5, train-LOO; independent of the trained core. |
| distinct sets | `synthetic_shift` and `synthetic_reference` have byte-identical recorded cores at every seed (same `objects` sha256): the shift only moves test rows, which R0 never reads. The pooled tables therefore use the 6 distinct sets (18 units per arm) and name the left-out set; the rule is automatic (a set whose cores equal an earlier set's sha256 at every seed is left out), and `units.csv` keeps every set with `core_sha256`. |
| metrics | AUROC and AP (sklearn) of the suspicion score against the true corruption mask; precision at 10, 30 and |corrupted| and recall at 30 of the order `np.lexsort((case_ids, -suspicion))`; for random the rank is the score. |

## loo_value orientation (settled)

The sign is right: value = L(S without c) - L(S), lowest first, and with a clean reference (`loo_value_val`) the
mislabeled cases are found (all-case AUROC 0.869 over the 6 distinct sets). The below-0.5 AUROC of `loo_value` (all-case 0.446, masked 0.413)
is real, not a sign error: with the train-LOO reference the queries carry the noisy labels, and mislabeled cases that
sit together support each other's wrong labels, so removing one raises the loss of the other mislabeled queries and its
value turns positive. `tests/test_t1_revise_detect.py::test_loo_value_is_inverted_by_a_noisy_reference_not_by_its_sign`
builds this case by hand (train-LOO AUROC 0, clean-validation AUROC 1).

Independently confirmed by the review: the synthetic noise draws duplicate sources from every base row, so corrupted cases have corrupted near-duplicates that support each other's wrong labels under the noisy train-LOO reference.
