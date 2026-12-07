# small_checks_20261207: small remaining T1 checks on recorded units (C1, B3, D1, G5/G6, B2)

Status: **exploratory, our choice, not a PI decision.** Every choice below is ours. Declared 2026-12-07 before any
part was run on r760.

Code: `tools/t1_small_checks.py` (one subcommand per item, plus `report` and `jobs`); tests
`tests/test_t1_small_checks.py` (synthetic data only). Nothing is trained or fitted and nothing is written under
`runs/`: every part reads recorded units (read only) and writes `results/t1/small_checks_20261207/<part>/`.
Shared core files (`model/nnknn_model.py`, `model/common/core.py`), Table 1 code and `tools/t1_run.py` are not used
for anything new and not edited.

    python tools/t1_small_checks.py maintable | dedup | explain | retain-ties | kcenter | b2
    python tools/t1_small_checks.py report          # after the others: dedup summary + index.md
    python tools/t1_small_checks.py jobs --out <jobs.jsonl>

Common rules: tasks are the 29 of `configs/t1/allcase_fix_20261206/` (14 classification, 15 regression, `__acft`
left out); a name is the config stem or the bare dataset name when unique (`wine` is ambiguous); an unknown or
ambiguous name stops the run before anything is read. Evaluation seeds 50, 51, 52 (retain parts: the retention seeds
30, 31, 32 of the recorded studies). Every part prints and writes `completeness.csv` (part, item, status, detail)
and exits 2 when an item is not ok (`--allow-missing` writes the tables and exits 0). Per-(task, seed) work of
`dedup` and `kcenter` is cached as JSON under the part's `units/` folder with the tool version, so a rerun resumes
(`--force` recomputes). Ties: classification exact on integer wrong counts, regression |d| <= 1e-9; pooled
comparisons W/T/L, GMR, Wilcoxon signed-rank and Holm as `tools/t1_paper_main_table.py`.

## C1 `maintable`: main table with the CB-CDH and pair-RF columns

| item | definition |
|---|---|
| source | `results/t1/paper_main_table/units.jsonl` (dump of `tools/t1_paper_main_table.py`, with pair-RF lines). Before any table, every unit line's cache key (event-file names, sizes, mtimes) is recomputed against `runs/t1/`; a missing or stale line stops the part (rerun the dump; cached lines are reused). |
| CB-CDH column | study `handoff_cbcdh_r760`, experiment `cbcdh_v1`, unit `F_cb` (diabets: `core_cb`, its F is the frozen-core reuse arm), method `cbcdh_cal` of record `rows`. Each cell is checked: split digest and `core_hash` equal to the pair-RF unit of the same (task, seed), equal n_test, and the CB-CDH unit's retrieval error equal to the pair-RF unit's (same retrieval). |
| pair-RF column | the dump's `pairrf_F` lines (diabets `pairrf_core`). |
| rank sets | mean rank over tasks where every method of the set is complete, ties averaged: `R29` (main methods without TabPFN, 29 tasks), `R29+2` (+ pair-RF, CB-CDH), `R29_core+2` (without ModernNCA), `R24+2` (with TabPFN on its 24 tasks), `R29_F=pairrf` and `R29_F=cbcdh` (the F column replaced), each also `_no_zebra` (both zebra tasks out, collapse finding F1). |
| pairwise | CB-CDH and pair-RF against every main method and each other, per scope (all, classification, regression, legacy, transfer, tabpfn24 and the `_no_zebra` ones), Holm within scope x family. |
| seeds / splits | `split_seed_check.csv`: per (task, seed) the number of methods and their n_test; the main-table build raises on split-digest disagreement. |

Inventory wording followed. Outputs: `maintable/{maintable.md, ranks.csv, pairwise.csv, cells.csv, split_seed_check.csv, summary.json}`.

## B3 `dedup`: duplicate rows and comparisons without duplicated test queries

| item | definition |
|---|---|
| data | the task's splits rebuilt as study allcase_fix (`tools/t1_insert_clean.load_data`, same preprocessing); each recorded unit's split digest and test targets must equal the rebuilt ones. |
| duplicate | exact equality of the preprocessed feature row (float32 bytes, -0.0 = 0.0). Counted: training duplicate groups, extra copies, groups with conflicting labels/targets; test rows with an exact duplicate among the training cases (and with a conflicting label); duplicates within test; validation rows duplicated in training. |
| methods (per-query test predictions) | all-case F retrieval and + pair-RF (handoff_pairrf_r760 `F_eval` state `test_predictions` p0_all / final; diabets `core_eval`), + CB-CDH (handoff_cbcdh_r760 `cal`), control core nnknn_ac retrieval (allcase_fix_20261206_r760 evaluation trial arrays) and its pair-RF (insert_clean_20261207_r760 `full_eval`), kNN, RF, CatBoost (main-table evaluation trial arrays). Each method's recomputed full-test error must reproduce its recorded error (classification exact wrong count, regression 1e-5 relative). |
| comparison | the same pairwise rules on two test subsets: all test queries, and the queries without an exact duplicate in the training cases; `verdict_changes.csv` lists per-task verdicts that change. |
| not covered | the NN-CDH F main column (per-query predictions only inside the ~33 GB retrieval-event units), and MLP / TabM / Linear / ModernNCA / TabPFN (not needed for the inventory question; can be added if their trial arrays exist). |

Outputs: `dedup/units/<task>__s<seed>.json`, then (`report`) `dedup/{dedup.md, duplicates.csv, comparisons.csv, verdict_changes.csv}`.

## D1 `explain`: worked explanation example

Core: the nnknn_ac control core of `allcase_fix_20261206_r760` as rebuilt and recorded by
`insert_clean_20261207_r760` (`ctx_full`, selected pair forest `full_l0`/`full_l1`, `full_eval`); seed 50.

Task rule (declared): the first task of each type, in registry order of the legacy tasks, whose representation is
raw features (so per-feature contributions are on the input features, not on MLP embeddings), zebra excluded
(collapse finding F1): `classification__digits` and `regression__body_fat`. The inventory's examples
(breast_cancer, airfoil) use the MLP representation; `--tasks` runs any task, and for an MLP task the contributions
are on the 16 embedding dimensions (said in the output).

Per task, two queries: test query 0, and the failure case (classification: the first test query whose recorded
pair-RF prediction is wrong, none wrong: the lowest true-class probability; regression: the largest absolute pair-RF
error, ties lowest index). For each: top-5 cases by retrieval weight (distance, score, weight, label/target), the
per-feature terms W_cd (q_d - c_d)^2 of the top-1 case (W = effective leaky glocal weights of the case; they can be
negative, and the share of negative weights and the negative part of the sum are reported), the per-anchor pair-RF
corrections of the top-K anchors (raw weight share, adapted solution, residual and renormalised terms) and the
prediction they add up to. Checks (fail loudly): the rebuilt core reproduces its recorded test error; recomputed
retrieval equals the recorded context (p0_all, top-K weights); the feature terms give the model's distance; the
anchor terms give the recorded final prediction at float32 resolution (1e-6). The inventory's CB-CDH per-case
correction is shown only as a separate, labelled block from the CB-CDH unit's recorded `first_test_trace` (query 0
on the main-table core, which is a different core). Outputs: `explain/{explain.md, explain.json}`.

## G6(a) `retain-ties`: tie rule 0.005 vs exact

Units: all-case cores `retain_ac_20261207_r760` (dumped with `tools/t1_retain_ac.dump_study`) and the masked studies
of `tools/t1_retain_table.STUDIES` (dumped with its `dump`; needed: plan_full_r760, handoff_newpol_r760,
retain_transfer_r760; absent optional studies are listed as ok). Policies bias_current, bias_normalized,
energy_compress, rc_cnn, kcenter, each against random, K 0.2 (`--K` adds 0.5, 0.75); metrics with and without the
finetune. Pairing as `tools/t1_retain_table.paired`. Rule `tol`: |d| <= 0.005 on the per-task seed mean (the
retain tables). Rule `exact`: classification equal summed integer wrong counts (n_test from the all-case `_core`
unit of the same task and seed, also used for the masked core: same split), regression |d| <= 1e-9.
Outputs: `retain_ties/{retain_ties.md, tie_summary.csv, tie_changes.csv, units_*.jsonl}`.

Inventory G6 also asks for the pre-tie-fix unit check and the `staging_incomplete` xps8960 units. Not done: the
first needs each masked unit's recorded code commit mapped through `reports/2026-11-22-graft-commit-map.tsv` and a
rerun of the selection on the rebuilt masked core (only `tools/t1_run.py` rebuilds masked cores); non-complete
units in scope are listed in `completeness.csv`.

## G5 `kcenter`: k-center direction, D vs D^T

Inventory wording: k-center keep-set Jaccard under D vs D^T. Per (task, seed 30-32, K 0.2): the all-case core of
`retain_ac_20261207_r760` rebuilt from its recorded state, D = `model.t1.maintenance.case_case_distance` (row = case
as query, column = stored case with its own weights), the recorded kcenter and random keep sets (`kept_case_ids`).
Reported: mean pairwise distance ((D + D^T)/2, off-diagonal) among kept, deleted and across; covering radius and
mean cover of the deleted cases by the kept centres; then k-center rerun through `run_maintenance` on the same audit
statistics with the distance replaced by D (must reproduce the recorded set: Jaccard 1, else flagged) and by D^T;
Jaccard of the keep sets, max |D - D^T|, share of zero distances. Direction check: the kept set is the selected
centres (not the complement) when kept spread > deleted and radius <= random's. Masked cores are not covered (rebuilt
only through `tools/t1_run.py`). Outputs: `kcenter/{kcenter.md, kcenter.csv, units/}`.

## B2 `b2`: October confirmation on the 14 OpenML fixed-split tasks

Declared deviation: B2 reads the recorded October report
`results/t1/p6_confirmation_revision/confirmation_report_20261020/report.json` (per-task log ratios and within-task
variances of E1, E2, E3a, E3b), not `runs/`: the October rows were never converted into run units here. The prereg
(`configs/t1/prereg_20261013.json`) sha256 must equal the report's, the recorded all-30 pooling must be reproduced
(GMR and one-sided p within 1e-9), and there must be 14 OpenML tasks (`tools/t1_confirm_report.is_openml`). Pooling as
`tools/t1_confirm_report.pool` (REML, Hartung-Knapp, one-sided p against the prereg margin), within-task variance
floored at the smallest positive one of the pooled tasks; Holm over E1-E3b on the OpenML-14 scope; legacy / transfer
subsets descriptive. E2's guards and the transfer check are not recomputed. The wine-dedup row is not computed (it
needs per-query October predictions of regression__wine, seeds 40-49). Caveat: OpenML outer folds may alias the
development seeds' folds. Outputs: `b2/{b2.md, b2.csv}`.

## Job estimates

One supervisor job per subcommand (`jobs`), single thread each (`OMP/MKL/OPENBLAS_NUM_THREADS=1`, torch 1 thread),
`retain-ties` with 2 dump reader processes; `report` runs after the others. Estimates are upper-side figures times
1.5, rounded up to 10 s:

| job | basis | est. s (x1.5) | mem GB |
|---|---|---:|---:|
| maintable | ~2700 dump lines' cache keys at 0.02 s + 87 CB-CDH units at 3 s + 120 s tables | 660 | 2 |
| dedup | 87 (task, seed): data build 15 s + 8 unit loads at 3 s | 5090 | 4 |
| explain | 2 tasks: data 15 s + 6 units + 60 s rebuild / retrieval / forest | 280 | 3 |
| retain-ties | ~6000 masked units at 0.6 s over 2 readers + ~3700 all-case units at 0.6 s + 120 s | 6250 | 3 |
| kcenter | 87 (task, seed): data 15 s + 4 units + 3 epoch-equivalents (audit, D, rebuild; `tools/t1_retain_ac.epoch_seconds` x 0.302 r760 calibration) + two greedy k-center passes (n K^2 / 2 copies at 2e8/s); memory 1 GB + 4 x 512 x n x D x 4 B + 12 n^2 x 8 B on the largest task, x 1.5 | 4360 | 8 |
| b2 | one JSON report | 90 | 1 |
| report | tables from cached lines | 120 | 1 |

Total about 4.7 h of job time, about 5.4 CPU hours (retain-ties' masked dump on two processes); peak 8 GB.
Nothing fits a pair forest, so the pair-RF rate (5.5e-5 s per pair row x feature) does not enter.
