# Handoff: CatBoost-style and TabM-style input preprocessing in front of NN-kNN (prep_20261208_r760)

Date: 2026-12-08. Status: **study complete** (0 missing units, final summary regenerated 2026-12-08 16:00 UTC).
**Exploratory, our choice, not a PI decision.** Three evaluation seeds (50, 51, 52).

## 0. Conclusion

No CatBoost-style or TabM-style input encoding improves NN-kNN with the pair random-forest adapter (pair RF), which is
our default pipeline.

- **TabM-style piecewise-linear encoding helps retrieval only.** With target-aware bins (`plet`) it beats the control
  on 18 of 28 tasks without the adapter (GMR 0.890, Holm p 0.054), and on 13 of 18 numeric-only tasks (GMR 0.842,
  Holm p 0.057). With pair RF it loses on 19 of 28 (GMR 1.043).
- **CatBoost-style target statistics do not help.** `cb` and `cbq` have GMR above 1 in both pipelines; `cbq` with
  pair RF is 1/1/7 (GMR 1.118, Holm p 0.055).
- **Re-selecting the temperature does not change this.** `q_tau` equals the control; `ple_tau` with pair RF is 8/0/20
  and loses on all 10 tasks with a categorical column (Holm p 0.014).
- **Ranks against the baselines hardly move.** The arm + pair RF mean rank is 3.71 to 4.22 across arms (control
  3.83); CatBoost stays first in every rank set (2.83 to 2.97).
- **No arm may be adopted from these numbers.** The declaration, written before launch, forbids selecting an arm on
  the evaluation seeds. There is no "best arm".

## 1. How to read the tables

- **Error**: classification wrong / n; regression RMSE on the standardised target. Lower is better.
- **W/T/L**: tasks where arm A has lower / equal / higher 3-seed mean error than B.
- **GMR**: geometric mean over tasks of error(A) / error(B). Below 1 means A is better.
- **p, Holm p**: two-sided Wilcoxon over per-task mean log ratios; Holm correction over the 7 arms within one scope
  and one pipeline.
- **Pipelines**: `ret` = retrieval only (the trained NN-kNN unit); `rf` = the same unit followed by the pair RF adapter.
- **Scopes**: all; classification (14 tasks) / regression (15); legacy (20) / transfer (9); no_zebra (without the two
  Zebra tasks); categorical (tasks with a categorical column) / numeric_only (18).
- An arm is compared only on the tasks where it changes the input, so task counts differ per arm.

## 2. What was run

Question (owner's order): put CatBoost's and TabM's input preprocessing in front of NN-kNN and see what happens.

Background fact that motivated the design: in our recorded baselines CatBoost, TabM and ModernNCA all receive the
same standardised + one-hot matrix as NN-kNN. Their own preprocessing (CatBoost's target statistics, TabM's quantile
transform and piecewise-linear embeddings) was never switched on. CatBoost's lead in the main table therefore comes
from the boosted trees, not from its categorical encoding.

The model in every arm is the all-case NN-kNN control (`nnknn_ac`), with each task's recorded all-case winner
hyperparameters, trained on encoded inputs. Only the input encoding changes.

| arm | numeric columns | categorical columns | tasks compared |
|---|---|---|---|
| `ac` (control) | standardised | one-hot | 29, recorded units, not retrained |
| `q` | quantile transform to normal (TabM recipe) | one-hot | 28 |
| `ple` | quantile transform + piecewise-linear encoding, quantile bins | one-hot | 28 |
| `plet` | quantile transform + piecewise-linear encoding, target-aware tree bins | one-hot | 28 |
| `cb` | standardised | out-of-fold target statistics + frequency counter | 10 |
| `cbq` | quantile transform | out-of-fold target statistics + frequency counter | 9 |
| `q_tau` | as `q`, temperature re-selected over {0.25, 0.5, 1, 2} | one-hot | 28 |
| `ple_tau` | as `ple`, temperature re-selected | one-hot | 28 |

- The 28-task arms exclude `classification__tabarena_363702` (no numeric column).
- `cb` / `cbq` were configured on 11 / 10 tasks. `regression__tabarena_363686` is excluded from their primary rows
  because every categorical group there has at most 2 categories, so the encoder is the identity (`cb` equals the
  control there, `cbq` equals `q`).
- Controls: `ac_ret` = `allcase_fix_20261206_r760` `nnknn_ac`; `ac_rf` = `insert_clean_20261207_r760` arm `full`
  (pair RF on `nnknn_ac`). `ac_rf` is not the main table's `pairrf_F`; both rank sets are given in section 5.
- Temperature for the two `*_tau` arms was chosen on development seeds 20 and 21. Nothing else was selected.
- Job counts, all finished with exit code 0: 161 training jobs (105 fixed-arm + 56 temperature) and 483 adapter jobs.

Full definitions: `configs/t1/prep_20261208/DECLARATION.md`.

## 3. Arm vs control

### 3.1 All applicable tasks

| arm | tasks | retrieval only: W/T/L | GMR | Holm p | + pair RF: W/T/L | GMR | Holm p |
|---|---|---|---|---|---|---|---|
| `q` | 28 | 15/2/11 | 1.003 | 1.000 | 13/2/13 | 1.000 | 1.000 |
| `ple` | 28 | 15/1/12 | 0.917 | 1.000 | 8/1/19 | 1.077 | 1.000 |
| `plet` | 28 | 18/2/8 | 0.890 | 0.054 | 9/0/19 | 1.043 | 0.751 |
| `cb` | 10 | 6/0/4 | 1.051 | 1.000 | 4/0/6 | 1.038 | 1.000 |
| `cbq` | 9 | 3/0/6 | 1.090 | 1.000 | 1/1/7 | 1.118 | 0.055 |
| `q_tau` | 28 | 16/2/10 | 0.959 | 1.000 | 15/2/11 | 0.999 | 1.000 |
| `ple_tau` | 28 | 17/0/11 | 0.924 | 1.000 | 8/0/20 | 1.108 | 0.168 |

### 3.2 By scope, retrieval only (W/T/L, GMR; Holm p in brackets where below 0.2)

| arm | classification | regression | legacy | transfer | no_zebra | categorical | numeric_only |
|---|---|---|---|---|---|---|---|
| `q` | 5/2/6, 1.036 | 10/0/5, 0.976 | 9/2/9, 1.010 | 6/0/2, 0.987 | 14/1/11, 0.992 | 4/0/6, 1.002 | 11/2/5, 1.004 |
| `ple` | 7/1/5, 0.870 | 8/0/7, 0.959 | 10/1/9, 0.872 | 5/0/3, 1.038 | 13/1/12, 0.958 | 4/0/6, 1.049 | 11/1/6, 0.850 (0.095) |
| `plet` | 7/2/4, 0.845 | 11/0/4, 0.930 | 12/2/6, 0.855 (0.099) | 6/0/2, 0.985 | 16/2/8, 0.933 (0.161) | 5/1/4, 0.982 | 13/1/4, 0.842 (0.057) |
| `cb` | 4/0/3, 1.022 | 2/0/1, 1.124 | 3/0/1, 0.951 | 3/0/3, 1.124 | 6/0/4, 1.051 | 6/0/4, 1.051 | n/a |
| `cbq` | 3/0/3, 1.050 | 0/0/3, 1.173 | 0/0/4, 1.091 | 3/0/2, 1.088 | 3/0/6, 1.090 | 3/0/6, 1.090 | n/a |
| `q_tau` | 6/2/5, 0.920 | 10/0/5, 0.995 | 10/2/8, 0.948 | 6/0/2, 0.988 | 15/1/10, 1.006 | 4/0/6, 1.002 | 12/2/4, 0.936 |
| `ple_tau` | 8/0/5, 0.877 | 9/0/6, 0.967 | 12/0/8, 0.883 | 5/0/3, 1.033 | 15/0/11, 0.964 | 5/0/5, 1.050 | 12/0/6, 0.860 |

### 3.3 By scope, + pair RF (W/T/L, GMR; Holm p in brackets where below 0.2)

| arm | classification | regression | legacy | transfer | no_zebra | categorical | numeric_only |
|---|---|---|---|---|---|---|---|
| `q` | 5/2/6, 0.996 | 8/0/7, 1.003 | 8/2/10, 0.994 | 5/0/3, 1.015 | 12/1/13, 1.012 | 4/0/6, 1.012 | 9/2/7, 0.993 |
| `ple` | 3/1/9, 1.170 | 5/0/10, 1.003 | 6/1/13, 1.098 | 2/0/6, 1.027 | 8/1/17, 0.989 | 2/0/8, 1.045 | 6/1/11, 1.095 |
| `plet` | 3/0/10, 1.090 | 6/0/9, 1.003 | 7/0/13, 1.048 | 2/0/6, 1.028 | 9/0/17, 1.002 | 2/0/8, 1.022 | 7/0/11, 1.054 |
| `cb` | 4/0/3, 0.995 | 0/0/3, 1.148 | 1/0/3, 0.968 | 3/0/3, 1.088 | 4/0/6, 1.038 | 4/0/6, 1.038 | n/a |
| `cbq` | 0/1/5, 1.102 | 1/0/2, 1.151 | 1/0/3, 1.114 | 0/1/4, 1.121 | 1/1/7, 1.118 (0.055) | 1/1/7, 1.118 (0.047) | n/a |
| `q_tau` | 7/2/4, 0.999 | 8/0/7, 0.999 | 10/2/8, 0.993 | 5/0/3, 1.014 | 14/1/11, 1.011 | 5/0/5, 1.011 | 10/2/6, 0.993 |
| `ple_tau` | 2/0/11, 1.221 | 6/0/9, 1.018 | 6/0/14, 1.133 | 2/0/6, 1.046 | 8/0/18, 1.012 | 0/0/10, 1.074 (0.014) | 8/0/10, 1.127 |

Facts from these tables:

- With pair RF, no arm beats the control after Holm correction in any scope. The only corrected results below 0.05
  are losses (`ple_tau` and `cbq` on the categorical scope).
- The retrieval-only gain of the piecewise-linear arms sits in the numeric-only tasks (GMR 0.84 to 0.86). On tasks with
  a categorical column it is absent (GMR 0.98 to 1.05).
- The two Zebra tasks carry a large part of the pooled numbers. Without them, `ple` + pair RF has GMR 0.989 instead
  of 1.077 and `ple_tau` + pair RF 1.012 instead of 1.108, but the task counts stay against the arms (8/1/17 and
  8/0/18). In the other direction, `plet` retrieval only weakens from 0.890 to 0.933 (Holm p 0.161).

## 4. Reference comparisons (not corrected for multiplicity)

| question | comparison | pipeline | tasks | W/T/L | GMR | p |
|---|---|---|---|---|---|---|
| Does re-selecting the temperature help `q`? | `q_tau` vs `q` | ret | 28 | 5/16/7 | 0.956 | 0.875 |
| | | rf | 28 | 7/17/4 | 0.999 | 0.424 |
| Does it help `ple`? | `ple_tau` vs `ple` | ret | 28 | 9/11/8 | 1.008 | 0.619 |
| | | rf | 28 | 5/11/12 | 1.028 | 0.025 |
| Does the quantile transform help on top of target statistics? | `cbq` vs `cb` | ret | 9 | 3/1/5 | 1.060 | 0.426 |
| | | rf | 9 | 1/0/8 | 1.083 | 0.027 |
| Do target statistics help on top of the quantile transform? | `cbq` vs `q` | ret | 9 | 3/0/6 | 1.082 | 0.164 |
| | | rf | 9 | 2/0/7 | 1.102 | 0.164 |

Adapter gain, that is the arm with pair RF against the same arm without it (all scope):

| arm | tasks | W/T/L | GMR | p | GMR without Zebra |
|---|---|---|---|---|---|
| `ac` | 29 | 16/4/9 | 0.809 | 0.023 | 0.937 |
| `q` | 28 | 16/3/9 | 0.800 | 0.010 | 0.953 |
| `q_tau` | 28 | 18/3/7 | 0.836 | 0.005 | 0.938 |
| `ple` | 28 | 13/5/10 | 0.943 | 0.144 | 0.964 |
| `plet` | 28 | 13/3/12 | 0.940 | 0.829 | 1.003 |
| `ple_tau` | 28 | 10/6/12 | 0.962 | 0.935 | 0.981 |
| `cb` | 11 | 8/0/3 | 0.930 | 0.175 | 0.930 |
| `cbq` | 10 | 3/1/6 | 0.958 | 0.625 | 0.958 |

Facts: the temperature re-selection keeps the old temperature on most tasks (16 or 17 ties out of 28 for `q_tau`,
11 for `ple_tau`). The adapter's gain is large on the standardised and quantile inputs and small on the
piecewise-linear inputs. Much of the pooled adapter gain comes from the two Zebra tasks.

## 5. Mean ranks against the recorded baselines

Each row puts one method in place of NN-kNN in the 8-method main-table set (29 tasks; arms that do not apply to a
task take the control's numbers there). Friedman p below 0.0001 in every set.

| method in the NN-kNN slot | its mean rank | CatBoost | TabM | ModernNCA | RF | MLP | Linear | kNN |
|---|---|---|---|---|---|---|---|---|
| `ac` retrieval only | 4.45 | 2.79 | 3.50 | 3.64 | 3.88 | 5.33 | 5.93 | 6.48 |
| `q` retrieval only | 4.33 | 2.78 | 3.53 | 3.62 | 3.93 | 5.41 | 5.83 | 6.57 |
| `q_tau` retrieval only | 4.34 | 2.78 | 3.55 | 3.57 | 3.91 | 5.43 | 5.84 | 6.57 |
| `ple` retrieval only | 4.14 | 2.88 | 3.59 | 3.60 | 3.88 | 5.45 | 5.84 | 6.62 |
| `ple_tau` retrieval only | 3.93 | 2.83 | 3.64 | 3.66 | 3.93 | 5.45 | 5.95 | 6.62 |
| `plet` retrieval only | 3.83 | 2.81 | 3.67 | 3.66 | 4.02 | 5.50 | 5.90 | 6.62 |
| `cb` retrieval only | 4.52 | 2.83 | 3.47 | 3.64 | 3.88 | 5.33 | 5.90 | 6.45 |
| `cbq` retrieval only | 4.66 | 2.76 | 3.53 | 3.64 | 3.84 | 5.29 | 5.83 | 6.45 |
| `ac` + pair RF | 3.83 | 2.91 | 3.64 | 3.69 | 4.02 | 5.47 | 5.86 | 6.59 |
| `q` + pair RF | 3.79 | 2.97 | 3.64 | 3.67 | 4.00 | 5.48 | 5.88 | 6.57 |
| `q_tau` + pair RF | 3.71 | 2.97 | 3.69 | 3.69 | 3.98 | 5.50 | 5.90 | 6.57 |
| `ple` + pair RF | 3.86 | 2.91 | 3.66 | 3.64 | 3.95 | 5.47 | 5.90 | 6.62 |
| `ple_tau` + pair RF | 4.09 | 2.84 | 3.64 | 3.60 | 3.90 | 5.43 | 5.88 | 6.62 |
| `plet` + pair RF | 3.98 | 2.86 | 3.64 | 3.64 | 4.00 | 5.45 | 5.84 | 6.59 |
| `cb` + pair RF | 3.98 | 2.90 | 3.64 | 3.72 | 3.95 | 5.40 | 5.86 | 6.55 |
| `cbq` + pair RF | 4.22 | 2.83 | 3.60 | 3.69 | 3.91 | 5.36 | 5.83 | 6.55 |
| main table `pairrf_F` | 3.57 | 2.97 | 3.71 | 3.74 | 4.09 | 5.47 | 5.86 | 6.60 |

All arms + pair RF ranked together with the baselines (15 methods): CatBoost 5.33, `q_tau` 6.31, ModernNCA 6.53,
`ac` 6.67, `q` 6.76, TabM 7.05, `cb` 7.34, `ple` 7.53, RF 7.69, `plet` 8.21, `cbq` 8.24, `ple_tau` 8.40, MLP 10.36,
Linear 10.86, kNN 12.71.

Facts: retrieval only, `plet` moves NN-kNN from rank 4.45 to 3.83, which equals the control with pair RF. With pair
RF the arms span 3.71 to 4.22 around the control's 3.83, and none reaches the main table's 3.57. Any sentence of the
form "preprocessing X reaches rank r" must name the arm and quote its own row.

## 6. Retrieval diagnostics (test rows, encoded inputs)

| arm | units | mean share of negative weight entries | mean share of cases with a negative entry | pooled share of queries with a collapsed top-1 | mean median effective neighbours |
|---|---|---|---|---|---|
| `ac` | 87 | 0.200 | 0.615 | 0.105 | 124.9 |
| `q` | 84 | 0.161 | 0.553 | 0.099 | 131.2 |
| `ple` | 84 | 0.214 | 0.762 | 0.035 | 123.5 |
| `plet` | 84 | 0.193 | 0.774 | 0.015 | 128.0 |
| `cb` | 33 | 0.301 | 0.818 | 0.157 | 190.1 |
| `cbq` | 30 | 0.267 | 0.867 | 0.160 | 207.6 |
| `q_tau` | 84 | 0.163 | 0.500 | 0.018 | 114.9 |
| `ple_tau` | 84 | 0.182 | 0.680 | 0.021 | 125.6 |

Facts: the piecewise-linear arms and both temperature arms cut the collapsed top-1 share from about 10% to 1.5 to
3.5%. Target statistics raise it to about 16%. Negative weight entries remain in every arm, because the model is the
unfixed control `nnknn_ac`. The `cb` / `cbq` rows cover a different task subset, so their neighbour counts are not
comparable with the other rows.

## 7. Per task, + pair RF (3-seed mean test error; blank = arm not applicable)

| task | ac | q | ple | plet | cb | cbq | q_tau | ple_tau |
|---|---|---|---|---|---|---|---|---|
| classification__balance | 0.0053 | 0.0080 | 0.0080 | 0.0080 | | | 0.0133 | 0.0080 |
| classification__breast_cancer | 0.0292 | 0.0234 | 0.0234 | 0.0322 | | | 0.0234 | 0.0205 |
| classification__digits | 0.0148 | 0.0185 | 0.0176 | 0.0204 | | | 0.0185 | 0.0185 |
| classification__iris | 0.0333 | 0.0444 | 0.0333 | 0.0444 | | | 0.0333 | 0.0444 |
| classification__tabarena_363614 | 0.0134 | 0.0122 | 0.0178 | 0.0123 | 0.0100 | 0.0211 | 0.0122 | 0.0178 |
| classification__tabarena_363623 | 0.0440 | 0.0490 | 0.0516 | 0.0512 | 0.0412 | 0.0444 | 0.0490 | 0.0582 |
| classification__tabarena_363626 | 0.2570 | 0.2610 | 0.2680 | 0.2600 | 0.2630 | 0.2790 | 0.2560 | 0.2760 |
| classification__tabarena_363681 | 0.2789 | 0.2818 | 0.2847 | 0.2858 | 0.3293 | 0.3324 | 0.2818 | 0.2847 |
| classification__tabarena_363702 | 0.0442 | | | | 0.0486 | | | |
| classification__tabarena_363704 | 0.2360 | 0.2319 | 0.2364 | 0.2306 | 0.2267 | 0.2378 | 0.2319 | 0.2364 |
| classification__tabarena_363711 | 0.1295 | 0.1265 | 0.1283 | 0.1301 | 0.1289 | 0.1295 | 0.1265 | 0.1301 |
| classification__wine | 0.0370 | 0.0370 | 0.0185 | 0.0185 | | | 0.0278 | 0.0185 |
| classification__zebra | 0.0000 | 0.0000 | 0.0455 | 0.0758 | | | 0.0000 | 0.0455 |
| classification__zebra_special | 0.0530 | 0.0227 | 0.2197 | 0.0682 | | | 0.0227 | 0.2500 |
| regression__abalone | 0.6538 | 0.6514 | 0.6619 | 0.6682 | | | 0.6551 | 0.6566 |
| regression__airfoil | 0.2443 | 0.2196 | 0.2169 | 0.2122 | | | 0.2196 | 0.2429 |
| regression__body_fat | 0.6042 | 0.6130 | 0.6057 | 0.6206 | | | 0.6130 | 0.6057 |
| regression__car | 0.2007 | 0.1954 | 0.2024 | 0.1789 | | | 0.1954 | 0.2024 |
| regression__diabets | 0.7357 | 0.7405 | 0.7324 | 0.7329 | | | 0.7405 | 0.7347 |
| regression__energy_efficiency | 0.0451 | 0.0443 | 0.0528 | 0.0501 | | | 0.0443 | 0.0528 |
| regression__student_performance | 0.3945 | 0.3995 | 0.3878 | 0.4210 | 0.4091 | 0.4105 | 0.3995 | 0.4021 |
| regression__tabarena_363625 | 0.3509 | 0.3516 | 0.3105 | 0.3221 | | | 0.3497 | 0.3180 |
| regression__tabarena_363631 | 0.1666 | 0.1766 | 0.1735 | 0.1677 | 0.2389 | 0.2436 | 0.1806 | 0.1787 |
| regression__tabarena_363675 | 0.4095 | 0.4196 | 0.4103 | 0.4250 | 0.4154 | 0.4092 | 0.4240 | 0.4297 |
| regression__tabarena_363686 | 0.3530 | 0.3515 | 0.3555 | 0.3705 | 0.3530 | 0.3515 | 0.3407 | 0.3555 |
| regression__tabarena_363693 | 0.7041 | 0.6965 | 0.6923 | 0.7033 | | | 0.6937 | 0.6903 |
| regression__tabarena_363705 | 0.3623 | 0.3607 | 0.3651 | 0.3670 | | | 0.3607 | 0.3623 |
| regression__wine | 0.7138 | 0.7087 | 0.7168 | 0.7106 | | | 0.7087 | 0.7110 |
| regression__yacht | 0.0810 | 0.0896 | 0.0893 | 0.0881 | | | 0.0840 | 0.0893 |

Largest movements against the control:

- **Worse**: Zebra tasks under piecewise-linear encoding (`zebra` 0.000 to 0.045 / 0.076; `zebra_special` 0.053 to
  0.220 / 0.250 for `ple` / `ple_tau`); target statistics on `tabarena_363631` (0.167 to 0.239) and
  `tabarena_363681` (0.279 to 0.329).
- **Better**: `tabarena_363625` under `ple` (0.351 to 0.311); `airfoil` under every quantile-based arm (0.244 to 0.212
  to 0.220); `car` under `plet` (0.201 to 0.179); `zebra_special` under `q` (0.053 to 0.023).

Retrieval-only per-task numbers are in `per_task.csv`.

## 8. Interpretation (ours, not established)

- Piecewise-linear encoding appears to give the retrieval stage part of what the pair RF adapter otherwise supplies:
  a non-linear response along each numeric feature. That would explain why the two do not add up, and why the
  adapter's gain shrinks from GMR 0.81 to about 0.94 on those arms. This was not tested directly.
- The gap to CatBoost is not explained by input encoding. This agrees with the per-task analysis
  (`results/t1/per_task_analysis_20261208/`), where "many categorical features" did not explain losses to CatBoost.
- The fall in collapsed top-1 retrievals under the piecewise-linear and temperature arms does not translate into
  lower error with pair RF, so top-1 collapse is not what limits the full pipeline.
- The target-statistics arms rest on 9 or 10 tasks. Their result is a weak negative, not a refutation.

## 9. Limits

- Three seeds, no arm tuned beyond the temperature. Each arm reuses the hyperparameters selected for standardised
  inputs; bin counts, prior weight and fold count were fixed by us.
- The input width is capped near 128 numeric dimensions, so wide tasks (for example digits, `tabarena_363705`) get
  only 2 bins per feature. For those tasks the piecewise-linear arms are a weak test.
- The control's temperature sits at the edge of the re-selection grid on 13 tasks (6 at 0.25, 7 at 2.0).
- The model under every arm is the unfixed control `nnknn_ac`, not the audit-fixed `nnknn_acft`. Preprocessing on
  top of the fixed model was not run.
- CatBoost's and TabM's preprocessing were not reproduced in full: one prior instead of CatBoost's three, no feature
  combinations, no ordered permutations; fixed instead of trainable embeddings for TabM.
- The Zebra tasks are small and move the pooled GMR strongly; read the no_zebra rows next to the pooled ones.

## 10. Not done

- The same arms on the audit-fixed model (`nnknn_acft`).
- A direct test of the "piecewise-linear encoding overlaps with the adapter" reading.
- Baselines with their own preprocessing switched on (CatBoost with `cat_features`, TabM with embeddings). The
  recorded baselines use the standardised + one-hot matrix.

The weekly report (`reports/NEURAL_CBR_REPORT_2026-12-08.md` and `_ZH.md`, point 14) already carries the final
numbers of this study, including the two temperature arms.

## 11. Where things are

| what | where |
|---|---|
| Declaration (design, encoders, rules) | `configs/t1/prep_20261208/DECLARATION.md` |
| Configs | `configs/t1/prep_20261208/<task>.yaml` (29) and `<task>__tau.yaml` (28) |
| Code | `model/t1/prep_variants.py`, `tools/t1_prep.py`, `PREP_VARIANTS` in `tools/t1_grid_search.py`, tests `tests/test_t1_prep_20261208.py` |
| Summary and tables | `results/t1/prep_20261208_r760/` (`summary.md`, `summary.json`, `comparisons.csv`, `per_task.csv`, `ranks.csv`, `diagnostics.csv`, `encoders.csv`, `completeness.csv`) |
| Runs and weights (r760 only) | `/mnt/largedata/NN-KNN/runs/t1/prep_20261208_r760/` |
| Logs and receipts (r760) | `/mnt/largedata/NN-KNN/logs/prep_20261208_r760/` |
| Controls | `results/t1/allcase_fix_20261206_r760/`, `results/t1/insert_clean_20261207_r760/` |

To regenerate the summary on r760 (reads `runs/` only, retrains nothing):

```
cd /mnt/largedata/NN-KNN/neural-cbr && source ../env.sh
/mnt/largedata/NN-KNN/.venv/bin/python tools/t1_prep.py summarize --study prep_20261208_r760
```

Exit code 0 means complete; exit code 2 means a unit is missing and `summary.md` then starts with INCOMPLETE STUDY.
