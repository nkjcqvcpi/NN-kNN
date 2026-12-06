# audit_probe_20261205: frequency of four audit failure modes on recorded T1 units (declared by us, 2026-12-05)

Status: **exploratory, our choice, not a PI decision.** Nothing here is confirmatory and no model is trained. The
probe reads recorded units under `runs/` and re-scores the recorded weights. It measures how often four failure modes
found by the mathematics audit of the NN-kNN core (`main/reports/nnknn_math_gradient_audit_2026-12-03.md`,
`nnknn_math_technical_audit_2026-12-03.md`) occur in those units. Code: `tools/t1_audit_probe.py`; tests
`tests/test_t1_audit_probe.py`. Output: `results/t1/audit_probe_20261205/` (`units/*.jsonl`, `units.csv`,
`per_task.csv`, `pooled.csv`, `report.md`).

    python tools/t1_audit_probe.py dump --studies <study> --tasks <task> --seeds <seed>   # one job
    python tools/t1_audit_probe.py report                                                # after all jobs

## Declaration

| item | value (our choice unless marked otherwise) |
|---|---|
| units | study `handoff_allcaseF_r760` (p1): arms `allcaseF` and `maskedF` (`<arm>_20261126`), 29 tasks, seeds 50-52, models `core` (`_core__tuned`, state `objects`) and `F` (`tuned__F`, `checkpoint.model_state` loaded into `build_model` with `bias_init: manual`; diabets: the declared reuse arm, so F is the core). Loaded with the functions of `tools/t1_faithfulness.py`. Study `revnoise_20261130_r760`: `revnoise_n10` and `revnoise_n20`, stage unit `_core` (state `objects`), 14 classification tasks, seeds 50-52. `--studies`, `--tasks`, `--seeds`, `--arms` select. |
| job | one (study, task, seed) = one process, one file `units/<study>__<task>__s<seed>.jsonl`, one line per unit (arm x model). A job's lines with this `probe_version` (ok or skipped) are reused on a rerun; error and missing lines are retried. A unit folder absent from the run root gives a `missing` line (completeness). |
| data | `make_splits` with the splits and datasets of the unit's config (`configs/t1/handoff_20261126/p1-allcase/<arm>/...`, `configs/t1/revnoise_20261130/classification__<task>__n10|n20.yaml`). Revnoise: `model.t1.label_noise.inject_label_noise` with the config's rate and salt rebuilds the noisy labels and the flipped rows; the core's stored labels must equal the rebuilt noisy labels exactly, else an error line. |
| checks before measuring | the rebuilt split equals the row unit's recorded `task.split_indices`; the stored cases equal the rebuilt training rows; `core.evaluate` (the code that produced the record) on the whole test split reproduces the recorded test metric: accuracy to 1e-6, standardized RMSE to 1e-5 (the faithfulness tolerances). Row: `tuned__retrieval_only` for the p1 core, `tuned__F` for F, `test_M0_accuracy_pre` of the first complete revnoise condition unit (alphabetical) for a revnoise core. A unit that fails is a `skipped` line with no numbers. During measuring, sqrt(relu(u)) from the captured pre-clamp sum must equal the model's distance to 1e-6. |
| model use | exactly as recorded: eval mode, `model.retrieve(x, exclude_identical=False, query_case_ids=...)`; masked units keep their `top_k` and `pre_topk_mask: true`, all-case units are dense. Weights, distances and the pre-clamp sum u are the model's own float32 tensors (u is captured by a forward hook on the glocal weightor: `torch.sum(weighted, -1)`, the same operation the model performs). |
| query streams | `train`: every stored case as a query with its stable id (leave-one-out by id, as `core.train_retrieval`); `val`; `test`. All rows of each stream (no subset). |
| P_true | per query, p = (w @ onehot) / max(sum, 1e-12) in float32 as `core.evaluate`; P_true = p[y]. Floored NLL per query = -log(q[y]) with q = (max(p,0) + 1e-8) / sum(...) (`classification_class_mass_loss` per query). For P_true = 0 and C classes this is -log(1e-8 / (1 + C 1e-8)) = 18.4207. |
| M1 (classification, masked units) | zero support: P_true = 0 exactly. zero_share = n_zero / n. zero_nll_share = (sum of floored NLL of the zero queries / n) / NLL_ref, NLL_ref = the recorded `test_loss_pre` / `val_loss_pre` of the row (p1 core; revnoise `test_M0_loss_pre`) or, where the row has none (train stream, F rows), the rebuilt mean floored NLL (`*_nll_ref_source` says which). zero_acc = accuracy on the zero queries (argmax of p). Dense re-score: z = b - d (the model's float32 values) in float64, self excluded on the train stream, w_dense = softmax(z / tau) over every eligible case; dense_acc, dense_nll (same floored formula), dense_zero_correct = zero queries correct under the dense weights. |
| M1 (regression) | n_eff = 1 / sum_i w_i^2 per query (median over queries); single = share of queries with exactly one case of w > 0. Reported for the masked units (computed for all). |
| M2 (classification, all units) | shares of queries with P_true < 1e-8, 1e-6, 1e-4, 1e-2 (strict; P_true = 0 is included); floor_nll_share = sum of floored NLL over queries with P_true < 1e-8 / sum over all queries, per stream; P_true quantiles 1%, 5%, 50% (linear). Revnoise train stream: the same per flipped and per clean row, and the share of floored training rows that are flipped. |
| M3 (all units) | W = leaky(G[:n]) @ leaky(F) with slope 0.001 (`GlocalFeatureWeight.forward`), float32. w_neg_entry_share = mean(W < 0); cases_any_neg_share = mean over cases of any(W_i < 0); cases_all_neg_share; w_min_over_mean = min(W) / mean(W); G_neg_share, F_neg_share of the raw parameters. Pairs: eligible (query, case) pairs (self excluded by id on the train stream); duplicate = the query's input vector equals the case's input vector exactly (counted separately: `pairs_dup`); non-duplicate pairs: neg_u = u < 0 (before the clamp), collapsed = model distance < 1e-8 (after the clamp; includes u <= 0), collapsed_emb_equal = collapsed pairs whose feature vectors (after the encoder, mlp units) are exactly equal; top1_collapsed = queries whose top-1 case (argmax of w; first index on ties) is a collapsed non-duplicate pair. Shares over non-duplicate pairs and over queries. |
| M4 (all units) | train stream only: exposure count_i = number of training queries with w_qi > 0; total_i = sum_q w_qi. Unexposed: masked units count_i = 0; all-case units total_i < 1e-6 (both counts are kept). Learned bias of unexposed vs exposed cases: mean, 10/50/90% quantiles; drift = b_i - b_init with b_init = the core's recorded `t1_bias_init.value` (knn_mean initializer; F continues the core, so the same reference); G_absdev = mean over the case's S entries of |G_is - 1/S| (the constructor's initial value). Exposure is measured with the final weights, not over training. |
| report | per task: 3-seed means of each unit's shares; pooled per study x arm x model x task type: count-weighted ratios (sum of counts / sum of queries or pairs over units) and plain means over units where marked `mean_`. A completeness block lists every line that is not `ok` with its reason. The reading section restates pooled numbers only. |
| memory | queries are batched so that the [B, n, D] float32 temporaries of `retrieve` fit `--mem-mb` (default 1024, about 3 such tensors). `core.evaluate` runs with the same batch size (rows are independent). Measured on a synthetic 3000-case model: peak RSS about 1.8 GB. |
| threads | torch 1 thread; OMP/OPENBLAS/MKL threads default to 1. One job per process; a runner can run jobs in parallel. |

## Known limits

- The probe sees the final recorded weights only. "Zero gradient" statements in the audit concern the training steps;
  the shares here are those of the recorded state (exposure and the floor during training are not reconstructed).
- The F rows of p1 can equal the core exactly (`F_equals_core`); those repeat the core rows.
- Revnoise units were not present on the host where the probe was written (accel); the revnoise path is covered by
  the tests only up to the loading code, which follows `tools/t1_revise_noise.py` (stage `_core`, rows
  `test_M0_*`) and is unverified on real units.
- Splits of seeds 50-52 were already used by p1; nothing here selects anything.
