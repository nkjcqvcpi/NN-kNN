# AC-Audit release protocol

The T1 entry point is [model.t1.ac_audit](../../../model/t1/ac_audit.py). The [engineering handoff](../../../reports/2026-12-17-ac-audit-handoff.md) describes how the recipe evolved and reports the benchmark results. The [manifest](selection.json) maps each task and seed to a retrieval checkpoint and its digest. The shared `NN-KNN/runs/` directory holds the fitted states. Set `NNKNN_RUNS` to point to an alternative run root.

## Use the release

```python
from model.t1 import ac_audit

task, seed = "classification__zebra", 50
core, data = ac_audit.load_with_data(task, seed)
X = data.X_test
retrieval_only = ac_audit.predict(core, X)
model = ac_audit.load_reuse(task, seed)
with_reuse = model.predict(X)
```

For new rows, pass a nonempty CPU tensor with the training preprocessing and column order. `load_reuse` expects unseen queries. For retrieval-only inspection use `load` or `load_with_data` and the wrapper's `predict` or `retrieval`. When retrieving for a training query, supply `query_case_ids` to exclude its own ID. Distinct rows with identical features remain eligible.

Classification returns per-class probabilities. Regression returns predictions on the current training scale. Recover original units with `prediction * data.y_scale[1] + data.y_scale[0]`.

| Argument to `load_reuse` | Behavior | Required Reuse records |
|---|---|---|
| `method="fixed"` (default) | Keep 25% of the original vote and 75% of a validation-weighted mixture of adapted votes | `ac_delta_20261217` and `ac_effect_20261217` |
| `method="anchor"` | Select the weight of the original vote together with the adapted votes on validation | Same two studies |
| `method="correct"` | Load the earlier out-of-fold correction with validation fallback | `ac_ost_20261217` and its recorded dependencies |
| `method="cross"` | Load the earlier query-level ExtraTrees correction | `ac_qctl_20261217` and its recorded dependencies |

The [case-difference loader](../../../model/t1/ac_delta_release.py) checks the retriever identity, function states and weights. The default uses its own fitted estimators. It requires no saved external benchmark predictors. Revise and Retain are disabled during prediction.

## Fit and select the retriever

1. Evaluate 29 tasks with seeds 50, 51 and 52. Remove the training cap, refit preprocessing on the complete training set and preserve the validation, maintenance and test rows in their original order. Five of nine configured caps had actually removed training rows.
2. [seeds.json](seeds.json) records the 87 validation-selected starting configurations from the 32-candidate comparison. Keep each starting representation, number of patterns and temperature rule. Temperature is fixed or set once to the mean initial fifth-neighbor distance divided by eight. Reuse an unchanged starting checkpoint when its training set is identical. Fit each new candidate from scratch.
3. Shuffle all training queries each epoch, using batches of 64 including the last partial batch. Each query votes over all cases except its own ID during training. Adam uses weight decay `1e-5` and gradient norm clipping at 0.5. With `m = ceil(n_train / 64)`, the epoch budget is `min(300, max(1, 19200 // m))` and patience is `min(40, 2560 // m)`. Stop once stale epochs exceed patience. Restore the best validation A state, including Adam.
4. Compare the following candidates for each task and seed, in declaration order. A zero coefficient disables only its explicit penalty. Case biases remain trainable. Regression locality enters early stopping when active.

| Candidate | Change from starting configuration |
|---|---|
| `anchor` | Full training set with starting hyperparameters |
| `bias` | Multiply the case-bias learning rate by 0.1 |
| `metric` | Multiply the joint learning rate for F and G by 3 |
| `encoder` | Multiply the MLP rate by 3 when an MLP is present |
| `nobias` | Set the explicit bias penalty to zero |
| `nolocal` | Disable the regression locality penalty |
| `none` | Disable both explicit penalties for regression |
| `soft` | Multiply all explicit penalties by 0.1 |
| `joint` | Bias rate ×0.1, MLP rate ×3 if present, explicit penalties off, metric rate unchanged |

5. Rank candidates on validation A and B separately by error, loss and declaration order. Pick the smallest mean rank, breaking ties by B error and then declaration order. Use the combined candidate pool for the release. The rate-only and penalty-only pools are diagnostic comparisons. The retrieval ranking does not use the downstream adapter.
6. Average the three seed errors per task, then average tasks within type. For comparisons, convert regression errors to units of the original reference training target standard deviation. The evaluation records also preserve the native error.

## Evaluation metrics

Report prediction and retrieval separately. Average queries within a split for ranking metrics, then average the three seeds within a task and give each task equal weight within its group. Keep the classification subset without the two Zebra tasks visible.

- **Prediction.** Accuracy and Exact Match (EM) coincide for a single class label. Report percentages and differences in percentage points. For continuous targets report RMSE and MAE in reference training standard deviations, plus R² on the test split. Compare the same task and seed coverage. An improvement raises Accuracy and R² or lowers RMSE and MAE.
- **Ranking.** Rank every training case by descending bias minus distance. Lower training row index breaks ties. Score the full ranking once for the shared retriever. Reuse changes solutions and leaves the ranking intact. Report MRR, Recall@K, Hits@K, Precision@K and nDCG@K for K in {1, 5, 10}. For these 29 tasks, the [existing T1 definitions](../../../tools/t1_sota_metrics.py) use target agreement as a proxy for relevance. The tasks have no human relevance judgments.
- **Relevance.** A matching class earns gain 1 and other classes earn 0. For regression let d be the absolute target difference in current training standard deviations. The binary threshold is d ≤ 0.25 and nDCG uses gain max(0, 1 − d). The target is used only for scoring after computing the ranking.
- **Denominators.** MRR uses the first relevant rank across the full case base. Hits@K counts queries with any relevant result. Precision@K divides the number of relevant results by K and Recall@K divides by all relevant training cases. With no relevant cases, assign zero to reciprocal rank, hits and precision and omit undefined recall. nDCG uses the logarithmic discount 1/log₂(rank + 1) and skips queries with zero ideal DCG. Report the omitted counts.

Run the [ranking evaluator](../../../tools/t1_ac_metrics.py) on UA/ECU servers with the selected retrieval states. For distributed execution pass `--plan` with a JSON array of unique `[task, seed]` pairs per host. Collect all 87 ranking units on the server holding `ac_effect_20261217` before the second command.

```bash
uv run --project ../main --no-sync python -m tools.t1_ac_metrics --study ac_metrics_20261217 --workers 4
uv run --project ../main --no-sync python -m tools.t1_ac_metrics --study ac_metrics_20261217 --summarize --workers 4
```

The summary joins verified ranking units to existing test predictions, checks the selected checkpoint and split, and writes `seeds.csv`, `tasks.csv` and `summary.csv` under `results/t1/ac_metrics_20261217/`. No model is refitted. The [benchmark tables](../../../reports/2026-12-17-ac-audit-handoff.md#case-retrieval-quality) separate the ranking scores from the final predictions.

### Top-ten fidelity

On the server holding the `ac_pair_20261217` contexts and the release states, replay the saved top ten cases with their renormalized weights. Both terms of each case difference use the same restricted case base. All fitted models remain frozen. Classification EM@10 compares the truncated class with the full predicted class. The regression analogue is the mean absolute difference between the two predictions in reference units.

```bash
uv run --project ../main --no-sync python -m tools.t1_ac_fidelity --study ac_fidelity_20261217 --workers 4
uv run --project ../main --no-sync python -m tools.t1_ac_fidelity --study ac_fidelity_20261217 --summarize --workers 4
```

## Rebuild and verify

Run from the `neural-cbr` worktree on a UA or ECU server with the shared datasets and run root. Historical starting records come from `sota_gap_20261213_r760` and `ac_radius_20261217`. The runner reuses completed units. For distributed runs use `--tasks`, `--seeds` and `--arms` to split work and collect all units before summarizing. CUDA hosts can use `--device cuda`.

```bash
S=ac_final_20261217
uv run --project ../main --no-sync python -m tools.t1_audit_final --study "$S"
uv run --project ../main --no-sync python -m tools.t1_audit_final_summary --study "$S" --workers 4
uv run --project ../main --no-sync python -m tools.t1_audit_release --study "$S" --workers 4
```

The last command checks rankings, model and data digests, case order, labels, rates, penalties, step counts and predictions. Only `--install` updates the manifest after verification. The restored configuration table is `results/t1/ac_final_20261217/resolved.csv`. See the [handoff](../../../reports/2026-12-17-ac-audit-handoff.md#reproducing-the-comparison) for the separate Reuse stages.
