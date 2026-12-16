# Experiment plan after Heuzi's findings of 2026-12-15

Date: 2026-12-16. Status: **plan, exploratory; working choices are ours, the PI decides**.

Source: `main/reports/nnknn_research_findings_2026-12-15.md` (sections cited as F1 to F10).
Code state: `neural-cbr` at `697f16b` (our work merged with the core sync `288a814`, ID-only leave-one-out).
The core change does not alter any existing family: every T1 family already passed
`exclude_identical` explicitly, and unit identity does not include source hashes.

## What changes

The line of work until 2026-12-15 treated the wide core (`wide`, `wide2`, `be`) as the model and `ac` as a baseline.
The findings question that reading on three points, and the plan follows them.

1. The reported 29.9% reduction of `be` against `ac` mixes architecture with protocol (F2). `ac` used one winner per task chosen on
   development seeds, early stopping on all validation rows and one configuration; `be_eval_top5` ranked 32 candidates per evaluation
   seed, stopped on half A and averaged five.
2. The Zebra failure of `ac` is a tuning-range effect (F4, F9): the audited all-case model with temperature 0.05 and learning rate
   0.05 or 0.1 reaches 100.00% and 98.48%. Our own diagnostic (`p25_gap`) agrees: raw inputs, which act like a low temperature,
   restore `ac`.
3. The glocal weight sets and the shared-weight ensemble are two ways to hold several feature views (F6). Whether more sets, or one
   vote per set, close the gap to `be` is untested (F7, F8).

## Round 9 arms (study `sota_gap_20261213_r760`, declaration section 19)

All arms: seeds 50 to 52, 300 epochs, patience 40, early stopping on validation half A, ranking by the mean of the half-A and
half-B ranks, test rows read after selection. This is the protocol of the recorded `be_eval` units, so `be` is not retrained and
both sides are treated alike. Each arm is reported as best single configuration (`pick1`) and as top-five average (`top5`).

| Priority | Arm | Family | Candidates | Tasks | Answers |
|---|---|---|---|---|---|
| 1 | `ac_eval` | `nnknn_ac` | the 32 points of the original all-case grid | 29 | F2: matched `ac` against `be` |
| 1 | `aca_eval` | `nnknn_aa_all_i` | the same 32 points, per-task penalties from the audit | 29 | F2: matched AC-Audit against `be` and `ac` |
| 2 | `ac_lt`, `aca_lt` | as above | F10 grid: lr 0.01, 0.05, 0.1; sets 1, 4, 16; temperature 0.05, 0.5; raw or MLP (36) | 18 small | F2.3, F9, F10: low temperature and high learning rate |
| 2 | `aca_cut` | `nnknn_aa_all` | the `aca_lt` grid | zebra, zebra_special | F4, F9: distance cutoff on identical splits |
| 3 | `aca_s1`, `aca_s4`, `aca_s8`, `aca_s16`, `aca_s32` | `nnknn_aa_all_i` | per count: temperature 0.05, 0.25, 1; lr 0.01, 0.05; raw (6) | 18 small | F7: number of weight sets |
| 4 | `acv_s1`, `acv_s8`, `acv_s16`; `acu_s8`, `acu_s16` | new: vote per set; uniform mixture | the same 6 per count | 18 small | F8: average after retrieval against mix before retrieval |

- The 18 small tasks are those with at most 1,100 training rows (digits, 1,077 rows, included; corrected from 17 on
  2026-12-16, before any unit ran; DECLARATION section 19.5, open choice 6). An arm that wins there is extended to all 29.
- Low-temperature arms stay separate from priority 1, so the 32-candidate comparison stays intact (F2.3).
- Priority 3 and 4 are read on single configurations first, without the top-five average (F8).
- Comparisons carry two extra scopes: without the two Zebra tasks (27), and per seed.
- Per-seed errors and predicted class counts are reported for the Zebra tasks (F4).

Pre-stated readings, descriptive only:

- F2: the share of the 0.7008 ratio that remains is `be_eval_top5 / ac_eval_top5` and `be_eval_pick1 / ac_eval_pick1`.
- F7: a count is better when its `pick1` error ratio against four sets is below 0.98 on the 18 tasks.
- F8: votes help when `acv_sK / aca_sK` is below 0.98 for K = 8 or 16; `acu_sK` separates late averaging from the loss of
  case-specific mixing; `acv_s1` must equal `aca_s1` up to numerical noise.

## Cost

Estimated from recorded fit times of `ac` (one thread): `ac_eval` 164 to 213 CPU-h, `aca_eval` 262 to 340 CPU-h; the small-task
arms together about 150 CPU-h (DECLARATION sections 19.6 and 19.7, corrected 2026-12-16: about 855 CPU-h for all
round-9 arms, the vote at 8 and 16 sets estimated 3-6 times dearer than one `nnknn_aa_all_i` fit). Higher learning rates select later epochs, so the low-temperature arms may cost more than estimated.
Everything runs on the r760 CPU; no GPU is needed.

## Work already running

| Item | State | Kept because |
|---|---|---|
| `p25_gap` second batch (published network against `ac` on iris, wine, breast_cancer, balance, digits) | running | it is the F2.3 comparison on real datasets |
| `p25_gap` low-temperature arms | done on Zebra; learning rates 0.05 and 0.1 to be added | F9: low temperature needs the higher rate |
| Round 7 (row cap off): `be_eval_full` | 451 of 480 | independent of this plan |

## Not planned

- No further work on `bea`, `be_pfn` or the pair-RF adapter on `be` until priority 1 is read.
- Heuzi's studies `zq15` and `wy15` are not rerun: their tools are not in the repository, and arms `aca_lt` and `ac_lt` cover the
  same grid on r760.

## Open choices for the PI

1. Protocol of the matched retest: `be_eval`'s (stop on half A, rank on both halves; used here) or the one of F9 (stop and rank on
   all validation rows; needs `be` retrained).
2. Which 32 candidates AC-Audit gets in the matched comparison: the original grid (used here) or one that includes temperature 0.05
   and learning rate 0.05 and 0.1.
3. Whether seeds 53 to 55 are added to the evaluation seeds.
