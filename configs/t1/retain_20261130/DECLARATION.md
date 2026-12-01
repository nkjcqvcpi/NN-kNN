# RETAIN stage pack (declared by us, 2026-11-30)

Status: **exploratory, our choice, not a PI decision.** The owner asked on 2026-11-30 for the RETAIN (case-base
maintenance) evidence of the IJCAI-27 paper to be completed overnight without waiting for the PI. Nothing below
replaces a PI decision, and no result of this pack is confirmatory.

## Purpose

The same-K comparison of our retention rules (bias_current, bias_normalized, provenance_only = Q) against the
established case-selection and data-valuation methods (rc_cnn, crr, bbnr, enn, energy_compress, knn_shapley,
loo_value) and the simple references (random, stratified, kcenter, coverage_reachability) already exists for the 20
legacy tasks plus synthetic_diag (`plan_full_r760/retention__*` and `handoff_newpol_r760/newpol_retention__*`, same
tuned masked core, K 0.2/0.5/0.75, seeds 30-32). This pack fills the 9 TabArena transfer tasks, which have no
retention unit under a tuned core, so the table can cover all 29 tasks.

## Declaration

| item | value |
|---|---|
| tasks | classification tabarena_363623, 363681, 363702, 363704, 363711; regression tabarena_363631, 363686, 363693, 363705 (QSAR 363697 excluded, owner's order 2026-11-23). `max_train: 3000` and `display` copied from `configs/t1/confirm_final_20261013/<tt>__tabarena_<id>.yaml`. |
| core | the tuned masked core of the frozen confirmation configs (`core_by_dataset` copied verbatim from confirm_final), 300 epochs / patience 40, `pre_topk_mask: true`, `bias_init: knn_mean`, as in plan_full. |
| protocol | copied from `configs/t1/handoff_20261126/p2-retention/newpol_<tt>.yaml`: train_loo statistics, min_per_cohort 2, case_id tie-break, finetune 30 epochs at lr x 0.1, metric after finetune plus `test_nofinetune_*`. |
| seeds | 30, 31, 32 (our choice). Every recorded retention unit uses 30-32, so the new rows pair with them; on TabArena tasks seeds 50-52 reuse the outer test folds of development seeds 20-22. Seeds 30-32 fall on repeat 0, folds 0-2, which no grid used for selection (the transfer grid's dev seeds 20/21 fall on repeat 6); they are not unseen, though: they were the evaluation folds of the 2026-11-24 review (`grid_masked_long_tabarena3000.yaml`, `grid_allcase_tabarena3000.yaml`, review_retention heavy units), whose test results were seen before the masked core was adopted. No leakage inside this pack. The project memory's evaluation seeds 50-52 are not used here; the owner decides which seed set the paper's RETAIN table reports. |
| budgets | K = 0.2, 0.5, 0.75 of the training cases, exact capacity (`n_cases == sel_K`). |
| experiments | `transfer_retention_<tt>.yaml` (experiment `retention__<tt>`, 7 policies random, stratified, bias_current, provenance_only, bias_normalized, kcenter, coverage_reachability; no efficiency block) and `transfer_newpol_<tt>.yaml` (experiment `newpol_retention__<tt>`, 7 external policies with the newpol settings fill_policy random, energy_margin 0.2, solve_tolerance 0.5 for regression; efficiency block kept, reliability block dropped). full_memory is not run: every unit records `fullmem_*`. This is the one deviation from the plan_full recipe (whose condition list starts with full_memory): each unit continues the RNG state the previous unit left, so every later finetune here starts from a different random stream than under plan_full. It biases nothing but the transfer rows are not a bit-exact replay of the legacy recipe. |
| study | `retain_transfer_r760`. Both experiments of one (task, seed) run on the same host so their `_core` units are identical (cross-host CPU arithmetic differs). |
| EnergyCompress at the paper's margin (optional arm) | `transfer_ecpaper_classification.yaml` (study `retain_transfer_r760`, same hosts as the newpol jobs) and `legacy_ecpaper_classification.yaml` (study `retain_ecpaper_r760`, the 10 legacy classification tasks, each on its plan_full host): experiment `ecpaper_retention__classification`, one condition `{policy: energy_compress, energy_margin: 0.1}`. Badra et al. (IJCAI-25) use hinge margin 0.1; our newpol arm uses 0.2. Pure config change: the fixed budget K and the post-selection finetune are kept, and the paper's best-visited-case-base selection is not implemented, so this arm reproduces the paper's margin only. Classification only, because the margin is read only by the classification hinge. RNG confound: energy_compress is the only condition of this arm, but the 5th condition of newpol (after rc_cnn, crr, bbnr, enn units with finetunes and efficiency probes), so its finetune shuffles from a different random stream. Compare energy_compress_paper with energy_compress on the no-finetune metric (`test_nofinetune_*`, deterministic given the core); the after-finetune difference mixes the margin with the finetune RNG. |
| summary | `tools/t1_retain_table.py` (reads only `runs/`, writes to `results/t1/retain_20261130/`): same-K table, ours-vs-external W/T/L (tie abs(d) <= 0.005 on 3-seed means), metric-vs-K curve, completeness. A task enters a pair only when both arms have all 3 seeds with equal `n_before`, `sel_K == n_cases` and identical `fullmem_metric_pre` and `fullmem_loss_pre` (the loss separates cores whose accuracy ties on small test sets). The curve is also written on one task set per policy (`taskset == common`, K > 0.05) so steps do not come from a change of task set. |

## Known limits

- The legacy units were recorded at older commits (cd77277, 4235e10); the new units run at 941e234 or later. The
  retention code paths look unchanged, but this was not proven bit for bit. The ecpaper legacy jobs retrain the core
  on the plan_full host; the table tool's fullmem check shows whether the new cores equal the recorded ones.
- The transfer cores are new units of a new study, so a 29-task table pools per-task differences from two studies.
- Run time and memory for the 3000-row tasks are extrapolated from untuned-core units (0.5-2x uncertainty); no
  full-size transfer job has been seen to finish (the accel smokes timed out on the core). A one-job smoke on the
  target host comes first.
- energy_compress here deviates from the paper in predictor (frozen NN-kNN core), reference set (train LOO), stopping
  rule (fixed K), protection floors, regression extension and finetune. The deviation table is to be written in the
  RETAIN report under `reports/` together with the results; this list is the record until then.
