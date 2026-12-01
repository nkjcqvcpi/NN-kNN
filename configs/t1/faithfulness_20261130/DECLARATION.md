# F1: explanation faithfulness by case deletion (declared by us, night 2026-11-30)

Status: **exploratory, our choice, not a PI decision.** Nothing here is confirmatory. No model is trained: the test
reads the recorded p1 units (`handoff_allcaseF_r760`, `allcaseF_20261126` and `maskedF_20261126`, seeds 50-52) and
re-scores the recorded weights. Code: `model/t1/faithfulness.py`, `tools/t1_faithfulness.py`, tests
`tests/test_t1_faithfulness.py`. Output: `results/t1/faithfulness_20261130/` (`units/*.jsonl`, `units.csv`,
`per_task.csv`, `tables.md`).

## Declaration

| item | value (our choice unless marked otherwise) |
|---|---|
| models | per arm, task and seed: the trained core (`_core__tuned`, state `objects`) and the F retrieval (`tuned__F`, `checkpoint.model_state`, loaded into `build_model` with `bias_init: manual`). Diabetes: its declared F is the frozen-core reuse arm (p1 DECLARATION), so its F retrieval is the core. |
| prediction explained | the retrieval (pre-adaptation) prediction only: the activation-weighted vote of the case labels, which is what the shown cases are an explanation of. The F adapter (post) prediction is not tested here (F2, not built). |
| data | `make_splits` with the splits and datasets of `configs/t1/handoff_20261126/p1-allcase/<arm>/<tt>__<name>.yaml`; full memory (slots = training rows, checked). |
| check before scoring | the rebuilt split must equal the row unit's recorded manifest `task.split_indices` (`split_check`), the activation engine's own check against `model.retrieve` (1e-4), then its full-memory metric on the whole test split must equal the unit row's recorded `test_accuracy_pre` (1e-6) or `test_rmse_pre` (1e-5, the recorded value is float32). Row unit: `tuned__retrieval_only` for the core, the F unit for F. A unit that fails is an error line, not a number. |
| queries | at most 2000 test rows per unit; larger test splits use a seeded subset `default_rng([seed, 20261130])` without replacement (e.g. 363631 has 17,980 test rows). |
| deletion | per query, scores of deleted cases set to -inf, then the model's own rule: all-case softmax, or the pre-top-k mask (next cases enter, as `retrieve(case_mask=...)` does). Pre-top-k members are picked by `torch.topk` over the model's own float32 scores with the same deletions, as the model picks them (exact ties occur, e.g. duplicate rows in abalone); the summary reports the largest difference between the undeleted prediction and the engine's prediction (0 in the smoke). |
| rankings | `act` (descending learned score z, equal to activation order and defined beyond k), `learned_dist` (ascending d = b - tau z: the learned metric without the bias), `euclid` (ascending Euclidean distance in the model's input space, to the stored case features), `random` (10 seeded uniform permutations per query; seed = the run seed). Ties by slot index. |
| m | 1, 2, 5, 10, 20, 50; an m not below the number of cases is skipped. |
| metrics | comprehensiveness (classification: drop of p of the full prediction's class after removing the top m, plus the flip rate and the accuracy after removal; regression: mean abs change of yhat and change of squared error, standardized units), sufficiency (the same when only the top m are kept, plus the kept-m argmax agreement), AOPC = the plain mean over the m of the grid that fit, without an m = 0 term (so the uneven grid weighs it toward large m); `aopc_*_lek` = the same mean over m <= k only (k = the model's top_k, the cases it shows), reported beside it. Under the pre-top-k mask, keeping the top m >= k cases by `act` leaves the prediction unchanged, so `act` sufficiency is 0 for every m >= k (comprehensiveness still changes, the next cases enter); explanation size (cases holding 50% / 90% of the activation mass), hard twin agreement (top-m majority vote, ties to the class ranked first; regression top-m mean) for m = 1, 3, 5 and the model's top_k. |
| summary | d = act - comparator per (task, seed); per arm and model: mean over tasks per seed, then mean and sd over seeds; W/T/L over tasks of the 3-seed mean d with ties |d| <= 0.005; only tasks with all 3 seeds ok. Classification and regression, all-case and masked, core and F are separate rows. |
| F equal to core | each F line carries `F_equals_core`: true when the F checkpoint's `model_state` equals the core's state dict exactly (F joint training that returned the core state) or for the reuse arm (diabets). Such F rows repeat the core rows; the summary counts and names them and they are not separate F evidence (smoke: 5 of 12 F lines). |
| resume and settings | every line carries `max_queries`, `n_random` and the git commit; a rerun reuses only ok lines with the same `max_queries` and `n_random`; `summarize` keeps the last line per (arm, task, seed, model) and lists the settings found. |
| threads | torch 1 thread; `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` default to 1 inside the tool (numpy BLAS). |
| reading of the record | multi-GB all-case units (retrieval events of every query) are read by `light_records`, one streaming pass over the TFRecord frames that decodes (and CRC-checks) only the frames holding `rec/row`, `rec/state/checkpoint` and the terminal record (TensorBoard's own loader checks every frame at about 3 MB/s, too slow for 3.5 GB files); frames above 16 MB (the retrieval-event arrays, up to 1 GB) are searched in 16 MB chunks and dropped unless they hold a wanted record, so memory stays bounded; the last session must end `_run/complete`; the checkpoint file is still SHA-256 checked when loaded. The full result-digest check of `load_run` is not repeated for those files (it is for units under 64 MB). |

## Known limits

- Removal of cases from a trained model's case base without retraining is the standard ERASER-style deletion test; it
  does not say what a model retrained without those cases would predict.
- Masked F shows at most k cases; for m > k, `act` removes cases beyond the shown ones in score order.
- All-case explanations are diffuse (abalone: about 290 cases hold 50% of the mass), so explanation size is reported
  next to faithfulness.
- Seeds 50-52 were already used by p1 for test evaluation; this analysis makes no model choice, so nothing here is
  selected on test rows.
