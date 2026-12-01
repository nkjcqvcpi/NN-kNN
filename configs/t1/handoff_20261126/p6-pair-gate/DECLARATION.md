# Pack p6: gated adaptation on the all-case retrieved-pairs Random Forest (declared by us, 2026-12-01)

Status: **exploratory, our choice, not a PI decision.** The design is the collaborator's proposal in
`reports/ADAPTATION_HANDOFF_2026-11-27.md` (sections "Three gating variants", "Preferred prediction rule", "Gate inputs
and training proposal", "Proposed first comparison and open questions"); every value the handoff leaves open was
picked by us (listed below) and every departure from it is listed under "Deviations". No result of this pack is
confirmatory.

Code: `tools/t1_pair_gate.py` (driver and summary), `model/t1/pair_gate.py` (cross-fitting, proposals, rule, gates,
losses, oracles, metrics), `tests/test_t1_pair_gate.py`. It builds on pack p5 (`../p5-pair-rf/DECLARATION.md`,
`tools/t1_allcase_pair_rf.py`), whose code and units are only read.

## Declaration

| item | value |
|---|---|
| study, experiment | suggested `handoff_pairgate_r760`, `pairgate_v1` |
| tasks, seeds, arms | as p5: 29 tasks of `p1-allcase/allcaseF/`, seeds 50-52, arms `core` and `F` (F skipped on `regression__diabets`) |
| ungated reference | the recorded p5 units of study `handoff_pairrf_r760` (`--pairrf-study`): context unit `ctx_<arm>` (frozen retrieval), eval unit `<arm>_eval` (the (leaf, mode) chosen there on validation) and the chosen candidate unit (forest on all training pairs). Never refit: the forest is unpacked, its validation prediction must reproduce the candidate unit's bit-exactly. Every gate variant uses that leaf and mode. |
| prediction rule | `final = base + sum_i g_i c_i`, `c_i = coef_i (a_i - s_i)`, i.e. `sum_i w_i [(1 - g_i) s_i + g_i a_i]` around the retrieval base. `res`: base = all-case retrieval `p0_all`, coef = raw all-case weight (classification: divided by the query's total weight); `ren`: base = renormalised top-K retrieval `p0`, coef = renormalised weight. A closed gate keeps the case's solution and weight; all closed = the mode's retrieval base, all open = the ungated forest (asserted at atol 1e-9 for every split, train included). Classification: clamp at 0 and renormalise, as p5. |
| cross-fitting (gate-training proposals) | 5 folds over the training rows, `numpy.random.default_rng(seed).permutation` dealt round-robin, assigned before any pair is built. Forest k (`<arm>_cf<k>`): p5's forest settings and `random_state = seed`, fitted on the retrieved-only pairs of the training queries outside fold k, each retrieving its K heaviest anchors among the cases outside fold k (renormalised as p5; both query and anchor outside fold k). A training query of fold k retrieves its K heaviest anchors among the cases outside fold k (raw weights kept, renormalised for `ren`; its `p0_all` stays the full leave-one-out retrieval) and gets its proposals from forest k. The anchor weights are the recorded all-case weights, recomputed once from the source model (checked to reproduce the context's top K exactly). |
| validation / test proposals | the ungated forest on the ordinary top K of the context (exactly the p5 rule). |
| variants | `ungated` (all open), `closed` (all closed), `query_gate` (one learned gate per query on the aggregated correction), `pair_gate` (the preferred shared learned gate per retrieved pair), `agree_gate` (non-learned: open a pair iff the tree agreement is at least a threshold), `oracle_query` and `oracle_pair` (use the test target; headroom diagnostics only). |
| learned gate | shared MLP, hidden [32, 16], ReLU, `p = sigmoid(.)`, float64; inputs standardised with the gate-training (cross-fit) statistics. Pair inputs (regression): query-to-case distance in the frozen train-standardised representation, applied weight `coef`, delta, std over trees of the per-tree delta, sign agreement (fraction of trees with the sign of the forest delta), log(1 + mean leaf support in training pair rows), log(1 + mean distinct query-role examples in the reached leaves), and the 4 neighbourhood statistics. Classification: distance, `coef`, max abs change of the case's class vector, change on the case's own class, std over trees of the per-tree same-class affinity, side agreement (fraction of trees on the forest's side of 0.5), the two supports, the 4 statistics. Neighbourhood statistics: nearest distance, weighted mean distance, activation concentration (sum of squared renormalised top-K weights), target disagreement (regression: weighted std of the case targets; classification: 1 - weighted majority share). Query gate inputs: the 4 statistics, the aggregated correction (regression: `sum c`; classification: max abs of `sum c` and `sum c` on the base's argmax class) and the weighted mean tree std. |
| training | local-expectation loss of the handoff: `z_i ~ Bernoulli(p_i)`; per case the final-query loss with case i off / on, the other sampled decisions fixed; `L = sum_i (1 - p_i) sg(C_off_i) + p_i sg(C_on_i)`, mean over queries. Squared error (regression), cross-entropy of the final class distribution (classification). Adam lr 1e-3, 300 epochs, minibatches of 256 queries (reshuffled per epoch), torch generator seeded `10*seed` (query gate) and `10*seed + 1` (pair gate). Logged per epoch (TensorBoard steps): sampled surrogate, sampled loss, hard-gated train loss and open rate, hard-gated validation loss and open rate. |
| checkpoint | the epoch (1..300) with the lowest hard-gated (`p > 0.5`) VALIDATION task loss; ties: earliest. |
| agree_gate threshold | from (0, .5, .6, .7, .8, .9, 1) on validation: lowest task loss, then error, then the lower threshold (0 = ungated). |
| oracles | `oracle_query`: open iff the full correction lowers that query's loss. `oracle_pair`: greedy best-improvement single-pair flips from all closed and from all open, per query the better end (never worse than either reference). Test targets are used only for these two rows, after everything else is fixed. |
| test | the selection record (checkpoints, threshold, validation rows) is written before the test target is read; the gate unit's context has no test target until then. Test scored once per variant. |
| recorded per unit | per variant: test error (1 - accuracy / RMSE in train-standardised units) and task loss (log loss / MSE), wrong count, gate-open rate (pairs), applied rate (queries whose prediction changed by > 1e-8), wrong-direction rate over all queries and among applied ones, pair-level wrong-direction rate (among open pairs with a non-negligible correction), total helpful and harmful loss change vs `closed`, helpful corrections discarded and harmful ones prevented vs `ungated` (counts and loss), largest single-query harm; validation error/loss/open rate of the non-oracle variants. |
| direction (our definition) | regression: an applied change is wrong when `change * (y - base) <= 0`; a pair when `delta * (y - s_i) <= 0`. Classification: wrong when the true class's probability is not raised (pair: the case's own vector). In classification the per-case distribution never raises the case's own class, so pairs whose case has the true class are always "wrong": read the classification rates as a structural diagnostic only (the handoff notes that wrong direction does not describe classification). |
| summary | `--mode summarize` reads only this study's gate units and writes `results/t1/<study>/pairgate_{summary.md,summary.json,rows.csv,blocks.csv,comparisons.csv}`: per arm, task type (with and without the two Zebra tasks) and variant the mean error/loss, rates and counts; per arm and scope (all, classification, regression, classification and all without Zebra) each variant vs `ungated` and vs `closed`: W/T/L over tasks on the 3-seed mean (classification ties exact on integer wrong counts, regression `|d| <= 1e-9`, as `tools/t1_paper_main_table.py`), GMR (0.5/n offset for classification), two-sided Wilcoxon with Holm within the family (arm, scope, reference; members: the other three non-oracle variants plus `ungated`/`closed`). Oracle rows are listed as headroom, untested. |
| threads | one torch thread, sklearn `n_jobs = 1`, `OMP_NUM_THREADS=1`. |

## Deviations from the handoff design (and why)

1. **Cross-fitting instead of a reserved gate-training split.** The handoff's first clean experiment reserves a gate
   subset before fitting retrieval and the forest. Here retrieval and the ungated forest are the recorded p5 units
   (fitted on all training rows), so the gate-training proposals come from 5-fold cross-fitted forests (the handoff's
   "later cross-fitting version"). Reason: the matched comparison asked for reuses the recorded retrieval and forest
   without retraining.
2. **Retrieval is not refit per fold.** The handoff requires a fully independent cross-fit to exclude held-out queries
   from supervised retrieval fitting. The frozen retrieval (and, for arm F, its joint training) saw every training row,
   including the held-out queries' labels; the case standardisation and the class prior also use all training rows.
   Only the forest is independent of the held-out queries.
3. **Different forest for gate training and deployment.** Gate-training proposals come from forests fitted on ~80% of
   the training queries and anchors, and a held-out query's anchors exclude its own fold (on average ~2 of its K=10
   anchors are replaced by the next-heaviest allowed cases); validation and test use the full forest on the ordinary
   top K. The gate is selected on validation with the deployment forest, which partly guards against this shift.
4. **Leaf support** is counted over all training pair rows (both directions) that the forest was fitted on reaching the
   leaf, not over each tree's bootstrap sample; distinct examples are distinct query-role examples (the case for the
   reversed direction).
5. **Classification agreement** for `agree_gate` and the gate input is "fraction of trees on the forest's side of 0.5
   same-class affinity" (our reading of "max class-affinity margin": the pair output is one affinity).
6. **Per-tree gating** (the handoff's first variant) is not implemented, as the handoff suggests deferring it.
7. **Gate inputs** do not include the raw query/case representations or their differences (listed by the handoff as
   candidates): we keep the gate small and representation-free.
8. **Selection metric (our choice, consistent with the handoff).** Learned checkpoints use the deterministic
   hard-gated validation task loss as the handoff asks; the `agree_gate` threshold uses the same loss (then error);
   the ungated (leaf, mode) stays the p5 choice (validation error first), so selection metrics differ between the
   forest and the gate.
9. **Training schedule.** The handoff fixes no budget: 300 epochs of 256-query minibatches, no early stopping (the
   checkpoint choice plays that role).

## Units

`runs/t1/<study>/pairgate_v1/<dataset>/{<arm>_cf0..<arm>_cf4, <arm>_gate}/s<seed>`. Cross-fit forests resume from their
last 16-tree step; an interrupted gate unit is computed again (deterministic). The gate unit holds the gate weights
(state `gates`), the selection record, per-epoch curves, rows (record `rows`) and test predictions/decisions.

## Run and summary

```
tools/t1_pair_gate.py --study handoff_pairgate_r760 --tasks <task> --seeds <seed> --arms core F
tools/t1_pair_gate.py --study handoff_pairgate_r760 --mode summarize      # reads runs/ only -> results/t1/<study>/
```

The job needs the task's `handoff_pairrf_r760` units (`--pairrf-runs` if not under the output run root) and its
`handoff_allcaseF_r760` source units (`--source-runs`), on the host that recorded them (parity is checked bit-exactly).
