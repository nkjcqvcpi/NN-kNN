# revnoise_20261130: REVISE on real tasks with injected label noise

Status: **exploratory, our choice, not a PI decision.** Written 2026-11-30/12-01 for the IJCAI-27 framework. Nothing
here is confirmatory and no value below replaces a PI decision.

Code: `model/t1/label_noise.py`, `model/t1/revise_detectors.py`, `tools/t1_revise_noise.py` (training entry point,
`--study` required, units under `runs/t1/<study>/revnoise_n10|revnoise_n20/<task>/<condition>/s<seed>/`),
`tools/t1_revnoise_summary.py` (reads only `runs/`, writes `results/t1/revnoise_20261130/`), tests
`tests/test_t1_revise_noise.py`. Config builder: `mkcfg.py` in this folder (copy of `/var/tmp/nnknn-revnoise/mkcfg.py`).

## Declaration

| item | value (our choice) |
|---|---|
| tasks | the 14 classification tasks of p1: balance, breast_cancer, digits, iris, wine, zebra, zebra_special, tabarena 363614, 363623, 363626, 363681, 363702, 363704, 363711. Zebra's all-case F core collapsed on 2 of 3 seeds in p1: kept, footnoted. Regression is not covered (no relabel; tier 2, not built). |
| seeds | 50, 51, 52 (the p1 seeds: the splits are the p1 splits; the noise draws are new). |
| core | the all-case F core of pack p1 per task: `base`, `core`, `core_by_dataset`, `core_selection_source`, `statistics`, `splits`, `datasets` copied verbatim from `configs/t1/handoff_20261126/p1-allcase/allcaseF/classification__<task>.yaml` (base path rewritten to the same `configs/t1/_base.yaml`). It is **retrained on the noisy labels** for every (task, rate, seed): the recorded F cores saw clean labels and cannot be reused. The core hyper-parameters themselves (`core_by_dataset`) were chosen by the p1 grid on **clean** labels (`review_gridallcase_r760`, screen seeds 20/21, refit seeds 30-32, other splits than 50-52): this is our choice and an optimistic setting for the core under noise. |
| noise model | uniform symmetric label noise: `k = floor(rate * n_train + 0.5)` training rows drawn uniformly without replacement, each relabelled uniformly to one of the other C - 1 classes. Rates 10% (`revnoise_n10`) and 20% (`revnoise_n20`). Class-conditional / asymmetric noise is not covered. |
| noise seeding | `numpy.random.default_rng([seed, round(rate*1000), salt])` with `salt = 20261130`, independent of the global RNG; applied after the split, to training labels only. Rate, salt and noise model are stated in each config (`datasets[].label_noise`), so they are part of every unit's config identity. |
| clean rows | validation and test labels stay clean. The core's early stopping (model selection) uses the clean validation rows; nothing in training reads which rows are corrupted (`case_truth`, `meta.true_labels` are only read by the simulated reviewer, the oracle flagger and the detection metrics). |
| flaggers (condition units) | `provenance_only`, `bias_only`, `random`, `oracle` (exactly as `revise.flag_ranking`), and new: `self_confidence` (core's train-LOO probability of the given label), `knn_shapley` (Jia et al. 2019 closed form on the core's learned retrieval scores, K = core top_k), `knn_shapley_raw` (raw Euclidean distance in model input space, K = 5), `loo_value` (L(S without c) - L(S), nll of the core's retrieval prediction), `knn_shapley_raw_valref` (Jia et al.'s original setting, see below). Ranking: lowest key first, ties by case id (`np.lexsort`, as `flag_ranking`). Raw distances are exact (no matmul expansion) and rounded to 1e-12, so exactly tied distances are ordered by case id inside KNN-Shapley too. The detector settings (`raw_k` 5, learned K = core top_k, distance, tie rule, `spec_version` 1) are stated in each config (`revise.detectors`) and checked against the code, so they are part of every unit's config identity. |
| reference set for KNN-Shapley / LOO / self-confidence | **primary: the noisy training set by leave-one-out** (each training case is a query against all other cases with its noisy label). No primary detector uses a clean label. **Second variant, named `*_valref`**: the clean validation rows as reference queries (`knn_shapley_valref`, `knn_shapley_raw_valref`, `loo_value_valref`). Only `knn_shapley_raw_valref` gets condition units (repair); all three are scored for detection. The valref variants see clean validation labels and therefore favour the baselines; note that the core itself also sees clean validation labels through its early stopping (all detectors that read the core inherit that). |
| detection metrics | AUROC (Mann-Whitney, average ranks for ties), AP (sklearn), precision at the noise count (lexsort order); all on the trained core before any edit; every condition unit carries every detector's values (`det_<detector>_{auroc,ap,pnc}`). |
| review budget | `b = floor(f * n_train + 0.5)`, f = 0.05 and 0.10 (`review_budget`, `review_budget_frac`); condition label `<method>_f05` / `_f10`. |
| repairs | (i) drop: the top-b flagged cases masked out of memory, no reviewer, no retraining (`test_M1drop_accuracy`, `_loss`); (ii) simulated oracle reviewer relabels the truly corrupted cases among the top-b: M1 edit only, M2 edit + 5 epochs at lr x 0.1, MC the matched control (same 5 epochs, no edit), as `revise.flagging_ablation`. |
| threads | `torch_threads: 1`, one job per (task, rate, seed). |
| test rows | scored once per unit for reporting; no choice is made on them. |
| summary rules | a task enters a comparison only with all 3 seeds; tie = |3-seed mean paired difference| <= 0.005; +- = sd over seeds of the per-seed mean over tasks. |

## Known limits

- Seeds 50-52 were already spent by p1 (splits reused; validity issue 5 of the 11-30 status report).
- Noisy labels may change the number of core epochs. Each job also runs 18 conditions x (5 M2 + 5 MC) = 180 retrain
  epochs; the job estimate is receipt x (1 + 0.6 x 180 / p1 core epochs), +-50%.
- `loo_value` in all-case softmax moves losses very little per removal; its orientation is checked by a hand example
  in the tests (harmful case = negative value = flagged first), not by any real-task result.
- The ablation runs the matched control once per condition (as the existing harness does), so MC is computed 18 times
  per job (half of the 180 retrain epochs); the summary checks that all copies agree and excludes a (rate, task,
  seed) whose copies or detection fields disagree (`checks.csv`).
- `provenance_only` can be inverted under label noise (AUROC 0.14 on a 15-epoch iris core in the review probe): read
  its Table 1 row with its orientation in mind; the flagger is used exactly as `revise.flag_ranking` defines it.
