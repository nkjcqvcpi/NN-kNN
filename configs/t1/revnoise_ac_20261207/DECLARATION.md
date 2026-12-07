# REVISE on all-case cores (`revnoise_ac_20261207_r760`): not run, by design

Status: **exploratory, our choice, not a PI decision.** Written 2026-12-06.

The planned study would rerun the label-noise REVISE study on the all-case `nnknn_ac` core. It is not run, because
the recorded study `revnoise_20261130_r760` (tables `results/t1/revnoise_20261204_full/`) already uses exactly that
core:

- `python tools/t1_retain_ac.py revise-check` (configs only): all 28 configs of `configs/t1/revnoise_20261130/`
  (14 classification tasks x noise 10% / 20%) have `pre_topk_mask: false` and a core equal to the nnknn_ac CoreConfig of
  `configs/t1/allcase_fix_20261206` (same winner, 300/40 epochs, batch 64, lr_glocal = lr_case,
  lr_feature = lr_case / 10, knn_mean warm start; the keys neither config sets are CoreConfig defaults in both).
- Audit probe `results/t1/audit_probe_20261205/report.md` (M4): 0.00% of cases unexposed on the 84 revnoise cores;
  the 33-61% unexposed and the strong bias drift belong to the masked handoff cores, not to REVISE.
- `results/t1/allcase_fix_20261206_r760/allcase_fix_summary.md` section 7: nnknn_ac equals the tools/t1_run all-case
  core on every classification task (0/14/0, d = 0).

A rerun with the same tasks, seeds 50-52, splits, noise draws (seeded by seed, rate, salt), flaggers and budgets would
retrain the same cores and repeat the recorded numbers. The all-case REVISE tables (AUROC of every flagger, repair
after flagging) are the recorded ones; no masked REVISE study exists, so a masked vs all-case comparison of flagging
AUROC is not available. If one is wanted, it needs a masked REVISE run (new code, a self-contained driver in place of
tools/t1_revise_noise.py, which is built on tools/t1_run.Runner): not done here.
