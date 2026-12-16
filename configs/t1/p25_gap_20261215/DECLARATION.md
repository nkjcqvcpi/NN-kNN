# p25_gap_20261215_r760: why is the current all-case core `ac` worse than the IJCAI-25 NN-kNN paper?

Status: **exploratory, our choice, not a PI decision.** A diagnostic, descriptive only: no decision rule, no claim.
Declared 2026-12-15 before any unit of this study was run; no result of this study is known. Owner's order of
2026-12-15: find out why the current `ac` is worse than the IJCAI-25 paper.
Amended 2026-12-15, still before any unit was run (three review suggestions): patience-100 selection rules and batch
size 32 from the authors' recorded Zebra run (sections 2-4), Zebra (b) pattern groups by generator block (section 4),
and a configuration-matched one-switch table (section 6).

Known context (other studies, not this one): `ac` on our T1 splits reaches accuracy 0.667 on zebra (seeds 50-52:
0.455 / 1.0 / 0.545) and 0.614 on zebra_special; an upstream rerun of the current softmax core under 10-fold gave 0.518
/ 0.523; the paper's Table 2 reports 0.982 (Zebra (a), w = 4, k = 5) and 0.932 (Zebra (b), w = 4, k = 5). Nobody had
run the paper's network in this repo.

Sources: paper `literature/cbr/ijcai/2025_ijcai_ye_nnknn-neural-network.pdf` ("P25"); the authors' testbed notebook
`nnknn.ipynb` at upstream commit fd957e9 (model code as 914899b) and its `config.yaml`; the legacy generator
`datasets/cls_small_data.py` (equal to fd957e9's `dataset/cls_small_data.py` except one commented Colab import).

Code (new files only; no existing module, tool, Table 1 path or shared core file changes):
`model/t1/nnknn_p25.py` (family `nnknn_p25`), `tools/t1_p25_gap.py` (runner, jobs, timing, summary),
`tests/test_t1_p25_gap.py`, `configs/t1/p25_gap_20261215/arms.json` (written by `tools/t1_p25_gap.py arms`; `arms
--check` compares it with the code).

## 1. The network and its six switches

Common to both ends (the same in P25 and in `ac`): per-feature squared differences weighted by glocal weights
`W = lrelu(G) lrelu(F)` (slope 0.001; S patterns F, ones when S = 1 else U[0, 1]; G = 1/S), distance
`d = sqrt(relu(sum_j W_nj (q_j - c_nj)^2))`, score `z_n = b_n - d_n` with a learned per-case bias, Adam with weight decay
1e-5, per-case parameters and F at one learning rate, gradient clipping at norm 0.5, prediction = argmax of the class
sums, one case per training row. Classification only: the notebook has no NN-kNN regression read-out (its
`RegressionNet` is a plain MLP) and every task here is a classification task.

| switch | P25 end (paper / notebook) | ac end (current core) |
|---|---|---|
| `act` | `sigmoid`: `a_n = sigmoid(8/A (b_n - d_n) - 4)` per case, no normalisation across cases; A = the initial bias value (fixed) | `softmax`: `a = softmax((b - d) / tau)` over the eligible cases (cases compete) |
| `case_weight` | `on`: learned per-case weight (init 1) multiplies `a_n` | `off`: none |
| `loss` | `ce_sums`: CrossEntropyLoss on the raw class sums `s_c = sum_n a_n cw_n [y_n = c]` as logits | `mass_nll`: ac's floored class-mass NLL of `s / sum s` |
| `loo` | `off`: a training query sees its own case | `on`: its own case excluded by case id |
| `scale` | `raw`: inputs as generated | `standard`: StandardScaler fitted on the case-base rows |
| `bias_init` | `knn_raw`: B = mean unweighted distance to the k-th nearest other case (k in {1, 5}), in the model's coordinates | `ac`: mean 5th-nearest learned distance under the initial W (ac's knn_mean rule) |

Either bias value is also A (the sigmoid slope reference). Tests: with every switch at the P25 end the initialisation,
forward pass, CE loss and one optimiser step equal a port of the notebook's code (loose tolerance); with every switch
at the ac end the initial bias, F, predictions, training loss with leave-one-out, best epoch and trained predictions
equal `allcase_fix` `nnknn_ac` (loose tolerance); each switch changes only its own part.

## 2. Where the paper, the notebook and this implementation differ (what was followed)

1. **Bias data.** The notebook computes B once, on all rows of the data set (`Xs`, test fold included), before the
   folds. Here B is computed on each unit's case base (the training rows the model stores). Followed: case base (no
   test rows enter training). Effect on the value: small (B from 99 vs 110 Zebra points).
2. **Folds.** The order says stratified 10-fold; the notebook uses `KFold(n_splits=10, shuffle=True,
   random_state=42)` (not stratified). Followed: the notebook (the question is the paper's number).
3. **Learning rate.** Text 1e-2, notebook Zebra cell 5e-2 (all three groups). Both are in the P25 grid.
4. **Patience.** Paper text: 40 epochs. Notebook `config.yaml`: 100. Saved notebook output of the authors' recorded
   Zebra 10-fold run (fd957e9, S = 1, "Average accuracy: 0.773", printed "0.773 (0.117)"): the cfg printed before it
   says patience 100. Followed: both, in the paper protocol. Every accuracy rule there (`test_acc`, `val_acc`) is
   recorded with patience 40 (paper text) and 100 (`test_acc_p100`, `val_acc_p100`: the recorded run), read from the
   same training curve; training continues until every rule has stopped, so each rule selects what a run stopped by
   that rule alone would select. `val_loss` (ac's rule) and the T1 protocol keep 40 (ac's value).
5. **Epoch budget.** Notebook 1000; ac's allcase_fix budget 300. Paper protocol 1000, T1 protocol 300.
6. **Batch size.** Notebook `config.yaml`: 100 for every data set. Saved notebook output of the recorded Zebra
   10-fold run: "Training started for 1000 epochs with batch size 32". Followed:
   both 100 (config) and 32 (recorded run) as grid values of `p25` and of every one-switch arm from the P25 end (batch
   varies last in grid order, 100 first); 64 (ac's) on the ac side. Whether the run behind Table 2 used 32 is unknown.
7. **Selection rule.** Notebook: after every epoch the test fold is scored; the state is kept when accuracy strictly
   improves (first epoch always kept); training stops when it has not improved for more than `patience` epochs; the
   reported number is that best accuracy. Implemented exactly so (`Rule`, `test_acc`).
8. **Seeding.** The notebook does not seed; here the construction and batch order are seeded by the fold (paper) or
   split seed (T1). No determinism flags.
9. **Batch order.** Notebook: DataLoader shuffle; here ac's `torch.randperm` with a seeded generator (both ends).
10. **Digits and Breast Cancer** are MinMax-scaled on the whole data set by the legacy generator; the paper protocol's
    `raw` is the legacy output; the T1 protocol's `raw` is the unscaled loader output (`model/t1/data._load_raw`).
11. **Zebra data.** Legacy: one data set (`np.random.seed(42)`). T1: `default_rng(seed)`, other y values per seed.
12. **Unused notebook parts.** `negative_weights` (neg_weight_flag False), case sampling (off for small data), feature
    extractor (none): left out.

## 3. Protocols

- **paper** (folds 0-9): legacy data, notebook folds. Each fold trains twice: `full` (case base = the nine training
  folds; rule `test_acc`: the paper's exact protocol) and `split` (a stratified validation part of the test fold's
  size, seed 1000 + fold, split off the nine folds; case base = the rest; rules `test_acc`, `test_acc_p100`,
  `val_acc`, `val_acc_p100`, `val_loss` on the same curve; the test fold is scored once from each rule's restored
  state). The `full` variant records `test_acc` and `test_acc_p100`.
- **t1** (seeds 50-59): `model/t1/data.make_splits` indices (60/20/20 stratified, split seed = evaluation seed), raw
  rows from `_load_raw`; rules `val_loss` (ac's early stopping: the arm's own loss on the validation rows, tolerance
  1e-9), `val_acc`, `test_acc` (reference only).
- **Why 10 seeds (50-59) instead of 3:** zebra has 22 and zebra_special 44 T1 test rows per seed, so one row moves
  accuracy by 0.045 / 0.023, and `ac`'s three recorded seeds already span 0.455-1.0. This is a diagnostic of a gap,
  not a result table; the 3-seed rule applies to result tables. The paper protocol has 10 folds anyway.
- Training runs until every rule of the variant has stopped (patience 40, and 100 for the `_p100` rules of the paper
  protocol) or the budget is spent, so each rule selects what a run stopped by that rule alone would select.

## 4. The ladder (arms; `arms.json` lists every configuration)

Hyperparameters: P25 side S in {1, 4} (Table 2's w), k in {1, 5} (Table 2), lr in {1e-2 (paper text), 5e-2 (notebook
Zebra cell)}, batch in {100 (config.yaml), 32 (saved output of the recorded Zebra run)}; ac side S in {1, 4},
tau in {0.25, 0.5, 1, 2} (ac's all-case grid), lr in {1e-3, 1e-2} (lr_case = lr_glocal), batch 64. k is a grid value
only where it has an effect (sigmoid with knn_raw: B sets bias level and slope); under softmax a uniform bias cancels,
and the `ac` rule fixes k = 5, so k is fixed at 5 there. tau is a grid value only under softmax (from ac's grid).

| arm | origin | switches flipped | configurations |
|---|---|---|---|
| `p25` | P25 | none | 16 |
| `p25_softmax` / `p25_nocw` / `p25_massnll` / `p25_loo` / `p25_standard` / `p25_acbias` | P25 | act / case_weight / loss / loo / scale / bias_init | 32 / 16 / 16 / 16 / 16 / 8 |
| `ac_like` | ac | none | 16 |
| `ac_sigmoid` / `ac_cw` / `ac_cesums` / `ac_noloo` / `ac_raw` / `ac_knnbias` | ac | act / case_weight / loss / loo / scale / bias_init | 4 / 16 / 16 / 16 / 16 / 16 |

220 configurations per task (120 on the P25 side, 100 on the ac side); 2200 units per (task, protocol). Units:
`runs/t1/p25_gap_20261215_r760/<protocol>/<task>/<arm>/<cid>/<f<fold>|s<seed>>` with TensorBoard curves per variant,
the `row` and `history` records, and the weights of every rule's selected state (`<variant>__<rule>`). A complete unit
is skipped; one complete with another config fails.

**Pattern check (paper claim: with w >= 2 on Zebra (b) one pattern ignores x and another ignores y).** Every unit
records, for each selected state, `lrelu(F)` and its row shares, the dominant pattern of each case (argmax of
`lrelu(G)`) counted by region, and the mean per-feature share of W by region. Regions follow the row origin: both
generators (legacy `Zebra_Special`, `datasets/classification_data._zebra`) concatenate two blocks of 110 rows, the
first with x on the grid 0, 10, ..., 100 (x decides the class; `x_relevant`, including the ten rows at exactly x = 100)
and the second with x = 100 + U[0, 100) (y decides the class; `y_relevant`). A raw-x threshold `x < 100` would put the
first block's x = 100 rows in the wrong region. The summary shows the record for the selected configuration of `p25`
and `ac_like` on zebra_special (readings paper_i, paper_i_p100, honest_ii, honest_ii_p100, t1_valloss).

## 5. Tasks

First batch: `zebra` (Zebra (a)) and `zebra_special` (Zebra (b)). Second batch: every other classification data set
of the paper's Table 2 that is also a T1 task: `iris`, `wine`, `breast_cancer`, `balance`, `digits` (Table 2 has Iris,
Zebra (a), Zebra (b), Wine, Breast Cancer, Balance, Digits; T1's classification tasks are iris, wine, breast_cancer,
balance, digits, zebra, zebra_special and seven TabArena tasks; the TabArena tasks are not in the paper).

## 6. Summary (`tools/t1_p25_gap.py summarize`; reads runs/ only; writes results/t1/p25_gap_20261215_r760/)

Readings (value = test accuracy; the configuration of an arm is chosen by the same criterion, mean over folds/seeds,
ties to the first in grid order): `paper_i` (full, test-fold selection: the paper's protocol), `paper_i_split` (the
same on the split variant's smaller case base), `honest_ii` (split, validation accuracy), `honest_ii_loss` (split,
validation loss), `t1_valloss` (ac's protocol, primary T1 reading), `t1_valacc`, `t1_oracle` (T1 test selection,
reference); `paper_i_p100`, `paper_i_split_p100`, `honest_ii_p100` are the same readings with patience 100. Tables:
accuracy per arm and reading; selection effect `paper_i_split - honest_ii` and case-base effect
`paper_i - paper_i_split` (paired by fold), for patience 40 and 100; the `p25` arm per (w, k, lr, batch) beside Table 2
(paper_i, paper_i_p100, honest_ii, honest_ii_p100, t1_valloss); one-switch differences from both ends paired by
fold/seed (mean, sd, min, max, up/tie/down) and `all` (ac_like - p25), each arm at its own selected configuration;
a configuration-matched one-switch table (4b, `switches_matched.csv`): each one-switch arm against its end arm at
identical shared hyperparameters (S, lr, batch; k where both arms use it; tau where both use it; a hyperparameter used
by one side only is listed per value, e.g. each tau of a softmax arm), paired by fold/seed, for every reading's
within-run rule, with no configuration selection, so a switch effect there contains no change of configuration (an
aggregate per switch for every reading, every pair for the main readings in the summary, every pair in the csv); a
mechanical reading table (the single switch with the largest absolute mean difference from each end, from the
configuration-selected table); the pattern table; completeness (writes its files and exits 2 when a unit of a task
that has any unit is missing). Everything is descriptive.

## 7. Running (r760, CPU; launching is reserved for the experiment-runner agent or the human)

`python tools/t1_p25_gap.py jobs --batch first` prints the 8 first-batch lines (per task and protocol, the P25-side arms
and the ac-side arms) and the summary; `--batch second` prints the second batch (iris and wine grouped the same way,
breast_cancer, balance and digits one line per arm and protocol). `--device cuda` is supported (useful for digits only).
Estimates from a few-second smoke on zebra (accel) before the amendment: 1-9 s per unit. After the amendment (2200
units per task and protocol, 8800 in the first batch; batch 32 runs about 3x the optimiser steps per epoch; paper
units train at least 101 epochs past the best epoch of the patience-100 rules instead of 41), by scaling, not
measured: first batch about 15-30 CPU-h, wall about 5-10 h with the 8 lines in parallel, the P25-side lines (1200 units
each, half at batch 32) being the slowest; `timing` on r760 before launch gives host numbers (its `--assume-epochs`
should be raised for the paper protocol). Second batch: iris and wine about as zebra; balance and breast_cancer about 5-25 CPU-h each;
digits several hundred CPU-h on CPU (cost per epoch grows with the square of the case base times the feature count):
run digits with `--device cuda` or after the others. `timing` prints per-task estimates on the target host.

## 8. Known limits

- Not a switch, so not isolated: batch size ({100, 32} vs 64), learning-rate grid ({1e-2, 5e-2} vs {1e-3, 1e-2}), epoch
  budget (per protocol, same for both ends). The `all` row (ac_like - p25) contains them; the one-switch arms do not.
  Batch 100 against 32 on the P25 side is visible per configuration (Table 2 section, `per_config.csv`).
- The configuration-selected one-switch table can include a change of configuration (each arm chooses its own); the
  configuration-matched table (4b) does not, but it covers only hyperparameters both arms share.
- `ac` used an MLP representation on balance, breast_cancer, iris and wine (its recorded winners); `ac_like` here is raw
  only, and its configuration is chosen on the evaluation seeds' validation rows (ac's on development seeds 20-21).
- The validation part of the paper protocol is small (11 rows on zebra), so `honest_ii` is noisy; selection on a
  part of this size is itself a source of error, which is part of what the comparison shows.
- The `split` variant's case base is smaller than `full`'s; the case-base effect is reported separately.
- `ac_knnbias` changes only a uniform bias level under softmax (it cancels up to weight decay): a near-null arm by
  construction, kept as a check. The order's switch definition was followed.
- One-switch effects are measured at one end each; interactions are visible only as the difference between the two ends.

## 9. Added 2026-12-15 after the first batch: low temperature and the paper's loss from the ac end (`lowtau`)

Status: **exploratory, our choice, not a PI decision.** Declared before any unit of these arms exists; no result of
them is known. Purely additive: three new arms appended to the ladder; no existing arm, grid, unit key, unit config,
reading or first-batch command line changes (`arms.json` keeps every earlier entry byte for byte; a test pins
fingerprints of the 14 ladder arms' entries, unit keys and unit configs as committed in 3e02ead).

What prompted it (first batch, exploratory, zebra / zebra_special, T1 protocol): with every switch at the P25 end the
network reaches 1.000 / 0.975; the ac-like end reaches 0.873 / 0.627. From the ac end the single switch that helps most
is `scale` (raw instead of standardised inputs, +0.13 / +0.21). From the P25 end switching only the loss to the
class-mass NLL loses 0.44 / 0.37.

Hypotheses (to be read descriptively, no decision rule):
- **H-tau.** The ac end fails on standardised inputs because its temperature grid (lowest value 0.25) is too soft once
  distances are of order 1; raw coordinates 0-100 act like a temperature about 30 times smaller. If so, the ac end on
  standardised inputs with a much lower tau should recover most of what `ac_raw` gains.
- **H-loss.** The class-mass NLL is the other cause. If so, replacing it with the paper's cross-entropy on raw class
  sums should help from the ac end as well, on top of the lower tau or of raw inputs.

Arms (ac origin: S in {1, 4}, lr in {1e-3, 1e-2}, batch 64, k fixed at 5 as on the whole ac side):

| arm | switches (others at the ac end) | tau grid | configurations |
|---|---|---|---|
| `ac_lowtau` | none (= `ac_like`, standardised inputs) | {0.005, 0.01, 0.02, 0.05, 0.1} | 20 |
| `ac_lowtau_ce` | `loss` = `ce_sums` (the paper's CrossEntropyLoss on raw class sums) | {0.005, 0.01, 0.02, 0.05, 0.1} | 20 |
| `ac_raw_ce` | `scale` = `raw`, `loss` = `ce_sums` (two switches) | ac's {0.25, 0.5, 1, 2} | 16 |

`ac_lowtau` tests H-tau alone, `ac_lowtau_ce` H-tau and H-loss together, `ac_raw_ce` H-loss on top of raw inputs (to be
read against `ac_raw` and `ac_cesums`). The new tau grid does not overlap ac's, so no configuration of `ac_lowtau`
equals one of `ac_like`; together they give a tau profile from 0.005 to 2 on standardised inputs. No paper-end
counterpart is added: the paper network on standardised inputs is the existing `p25_standard` (its sigmoid slope
8/A scales with the bias B computed in the model's coordinates, so it has no temperature knob to extend).

56 configurations per task; 560 units per (task, protocol); same protocols, folds, seeds, epochs, patience, rules and
readings as the ladder. Tasks: zebra and zebra_special first (`jobs --batch lowtau`: one line per task and protocol
with the three arms), then the second-batch tasks (`jobs --batch second` now includes the three arms: one more grouped
line per protocol for iris and wine, one line per arm and protocol for breast_cancer, balance and digits).

Summary: a new section 8 (`lowtau.csv`, `lowtau_tau_profile.csv`): per reading and task, each new arm at its own
selected configuration with its selected tau, and its difference to `ac_like`, `ac_raw`, `ac_cesums` and `p25` (each
at its own selected configuration, selected tau shown), paired by fold / seed (mean, up/tie/down); and a tau profile
for the main readings (per tau value the configuration over S and lr chosen by the reading's criterion, for `ac_like`,
`ac_raw`, `ac_cesums` and the three new arms). The ladder sections list the new arms as extra rows where they iterate
over every arm; `completeness.csv` gains a `batch` column (`ladder` / `lowtau`), and a task's summary counts the
lowtau units as missing until they are run.

Known limits: the comparison with `ac_like` and `ac_raw` mixes the tau grid change with each arm's own configuration
choice (the tau profile shows each tau separately); `ac_raw_ce` changes two switches at once, so its difference to
`ac_like` is not a one-switch effect (against `ac_raw` it is the loss switch, against `ac_cesums` the scale switch).

## 10. Added 2026-12-16 after Heuzi's findings of 2026-12-15: low temperature with a high learning rate (`hlr`)

Status: **exploratory, our choice, not a PI decision.** Declared before any unit of this arm exists; no result of this
arm is known. Already read when it was declared: the first batch and the `lowtau` arms of section 9 on zebra and
zebra_special (both protocols; the lowtau results were read and motivate the plan), and Heuzi's findings below. Purely additive: one new arm appended after the lowtau arms; no existing arm, grid, unit key, unit config,
reading or command line of the `first`, `lowtau` or `second` batch changes (`arms.json` keeps every earlier entry byte
for byte and gains an `hlr` entry at the end; the fingerprint tests of section 9 still pass, and the `second` batch is
pinned to the ladder and the three lowtau arms).

What motivates it: Heuzi's findings (`main/reports/nnknn_research_findings_2026-12-15.md`, F4 and F9; plan
`reports/2026-12-16-replan-after-heuzi-findings.md`) report that a low temperature needs a learning rate of 0.05 or
higher: the audited all-case model with temperature 0.05 reaches 100.00% / 98.48% on Zebra with learning rate 0.05 /
0.1, while at learning rate 0.01 it stops at the first epochs. The lowtau arms of section 9 lowered the temperature but
kept ac's learning rates {1e-3, 1e-2}, so they do not test this.

Hypothesis (descriptive, no decision rule):
- **H-lr.** At the ac end on standardised inputs, tau 0.05 or 0.1 combined with lr 0.05 or 0.1 recovers more of the gap
  to `p25` than the same temperatures at ac's learning rates (`ac_lowtau`).

Arm (ac origin, every switch at the ac end, standardised inputs; batch 64, k fixed at 5 as on the whole ac side):

| arm | switches | tau | lr | S | configurations |
|---|---|---|---|---|---|
| `ac_lowtau_hlr` | none (= `ac_like`) | {0.05, 0.1} | {0.05, 0.1} | {1, 4} | 8 |

Its configurations share tau with `ac_lowtau` (0.05, 0.1) but no learning rate, so no configuration equals one of
`ac_lowtau` or `ac_like`. 8 configurations, 80 units per (task, protocol), 320 in all; same protocols, folds, seeds,
epochs, patience, rules and readings as the ladder. Tasks: zebra and zebra_special only (`jobs --batch hlr`: one line
per task and protocol, 4 lines and the summary; `--batch all` appends them after the second batch). On other tasks the
arm is not declared: `completeness.csv` does not count it there (batch label `hlr`), `run --arm all` skips it there,
`run --arm ac_lowtau_hlr` refuses those tasks, `timing` counts its units only on zebra and zebra_special, and summary
section 1 lists it only on a task where it has units (so the layout without hlr units is unchanged; added 2026-12-16,
before any unit of this arm ran).

Summary: section 8 gains a subsection 8c, written only when an `ac_lowtau_hlr` unit exists: per reading and task, the
arm at its own selected configuration [tau, lr] and its difference to `ac_lowtau`, `ac_like`, `ac_raw` and `p25` (each
at its own selected configuration), paired by fold / seed (mean, up/tie/down), the rows appended to `lowtau.csv` with
`arm_lr` / `reference_lr` columns; and a (tau, lr) profile for the main readings of `ac_lowtau` and `ac_lowtau_hlr` at
tau 0.05 and 0.1 (per cell the best S by the reading's criterion), appended to `lowtau_tau_profile.csv` with an `lr`
column.

Cost (scaled, not measured): like `ac_lowtau` per configuration; higher learning rates may stop later (F9 reports best
epochs 71-278 at lr 0.05), so up to the full budget (1000 epochs paper, 300 T1). About 2-4 CPU-h for the 320 units.

Known limits: the comparison with `ac_lowtau` mixes the learning-rate change with each arm's configuration choice (the
(tau, lr) profile shows each cell); Heuzi's numbers come from the audited model under another protocol, so this arm
tests the direction of the finding on the plain ac end, not its size.
