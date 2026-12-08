# ablate_20261208_r760: do the per-case bias and the per-case feature weights earn their place?

Status: **exploratory, our choice, not a PI decision.** Every choice below is exploratory, our choice, not a PI
decision. Declared 2026-12-08 before any unit of this study was run; no result is known.

Question for the paper: the all-case NN-kNN core scores case n for query q as `z_n = b_n - d_n(q)` with a learned
per-case bias `b_n` and a learned per-case diagonal metric `d_n(q) = sqrt(sum_d W_nd (q_d - c_nd)^2)`,
`W = leaky(G) @ leaky(F)` (per-case mixing `G` [N, S] of S shared patterns `F` [S, D]), and predicts with
softmax(z / tau) over every stored case. Without `b` and with one `W` for all cases this is a learned-metric soft
kNN; without learning anything it is a plain soft kNN. Do `b_n` and the per-case `W_n` earn their place, or is the
model a weighted kNN?

Code: `model/t1/ablate_core.py` (freezing, counts), opt-in families in `tools/t1_grid_search.py` (`ABLATE_CORE`; no
existing family changes), `tools/t1_ablate_core.py` (config generator, pair-RF driver, summary), tests
`tests/test_t1_ablate_core_20261208.py`. The shared core files (`model/nnknn_model.py`, `model/common/core.py`) are
used, not edited; nothing touches Table 1 or `tools/t1_run.py`.

## Arms (grid families; every arm is the `nnknn_ac` code path with parameters frozen)

Every arm is built by `allcase_fix.build` (same RNG use as the control) and trained by `allcase_fix.train` (same
optimizer groups, batch order, leave-one-out by id, early stopping on the validation loss); a frozen parameter has
`requires_grad` false, so `make_optimizer` leaves it out and it never moves. Task's all-case winner
(`configs/t1/handoff_20261126/p1-allcase/allcase_grid_selection.json`: representation, S, lr, tau), `selection: fixed`,
the control's epochs / patience (300 / 40), evaluation seeds 50, 51, 52, torch threads 1, the control's dataset entry
and splits. With nothing frozen the fit equals `nnknn_ac` bit for bit (tested, raw S = 1 and mlp S = 4, both task
types).

| arm (family) | per-case bias b | per-case mixing G | patterns F | representation | what it is |
|---|---|---|---|---|---|
| `ac` (control) | learned (knn_mean start) | learned | learned | winner's | recorded `nnknn_ac` units of allcase_fix_20261206_r760; **never retrained** |
| `nob` (`nnknn_abl_nob`) | 0, frozen | learned | learned | winner's | (a) no per-case bias |
| `shw` (`nnknn_abl_shw`) | learned | frozen at init 1/S | learned | winner's | (b) shared feature weights |
| `wknn` (`nnknn_abl_wknn`) | 0, frozen | frozen at init 1/S | learned | winner's | (c) learned-metric soft kNN with temperature |
| `knn` (`nnknn_abl_knn`) | 0, frozen | e_1, frozen | e_1, frozen (W = 1) | raw | (d) plain soft kNN, the floor |

- **No bias (a).** `b` is set to 0 and frozen. Softmax over cases is invariant to a constant shift, so this is the
  same as freezing b at its uniform knn_mean warm start: the arm removes the *per-case* part of the bias exactly.
- **Shared weights (b): why freeze G rather than S = 1.** `NN_KNN_Model` initialises every row of `G` to
  `softmax(ones(S)) = 1/S`; frozen there, every case has the same mixing and `W_n = (1/S) sum_s leaky(F_s)` for all n:
  one weight vector for all cases, learned through the same `F` parameters, initial value, learning rate and optimizer
  group as the control, starting from exactly the control's initial W. The alternative "one pattern" (S = 1) is not
  shared: each case keeps a learned scalar `leaky(g_n)` (a per-case bandwidth), and it would also change the winner's S.
  The S patterns of a frozen-G arm collapse to their mean, so the effective learned metric has D' degrees of freedom
  (counted as such in `weight_dof`; `patterns` counts the S x D' raw entries).
- **Both (c).** = soft kNN with a learned diagonal metric and the winner's temperature; with representation `mlp`
  (10 tasks) the metric sits on the MLP features learned jointly with it (the MLP stays: it is not per-case).
- **Plain soft kNN (d).** Nothing learned: `W` exactly 1 (`F` row 1 = ones, other rows 0; `G` column 1 = 1, others 0,
  so `W_nd = leaky(1) leaky(1) = 1`), `b` = 0, representation `raw` (no MLP), the winner's tau, Euclidean distance of
  the preprocessed inputs (model/t1/data.py: standardised numerics, one-hot categoricals). Not trained (no trainable
  parameter); validation loss recorded once. Tau is the winner's, which was selected with learned weights whose
  scale differs (W starts at mean 1 for S = 1, about 0.5 for S > 1 and then moves), so this floor is not tau-tuned;
  declared, and the reason it is a floor, not a baseline (the main table's tuned kNN is the baseline).

Learned-parameter counts per unit (`parameter_counts`, recorded in every arm's trial row under
`allcase_fix_diagnostics.ablation.counts`; the control's from its recorded model state): bias N, mixing N x S,
patterns S x D', encoder (MLP); `per_case` = bias + mixing, `shared` = patterns + encoder. Tau is selected, not
counted. `negative_weights` (an unused parameter of NN_KNN_Model) is not counted in any arm.

## Downstream: pair random-forest adapter

`tools/t1_ablate_core.py pairrf` fits the adapter on each recorded arm unit through `tools/t1_insert_clean.adapter_arm`,
called unchanged: the identical recipe that fitted it on the control (insert_clean_20261207_r760 arm `full`) and on
`nnknn_acft` (tools/t1_fix_pairrf.py): K = 10, Heuzi's `local_pair_random_forest` leaf 5 / 20, leaf x res / ren chosen
on validation, test once. Checks before anything is fitted: the unit's split digest equals the task's, the reloaded
arm carries its declared spec and reproduces its recorded test error (classification exactly, regression 1e-5
relative), the adapter context's retrieval error equals the unit's (1e-6). A missing arm unit fails the job ("never
trained here"); a complete adapter unit is never recomputed.

Units: `runs/t1/ablate_20261208_r760/<task>/<family>/evaluation/<cid>/s<seed>` (grid) and
`runs/t1/ablate_20261208_r760/insclean_v1/<task>/{ctx_<arm>, <arm>_l0, <arm>_l1, <arm>_eval}/s<seed>` (adapter).
Event paths stay more than 20 characters below 240 under `/mnt/largedata/NN-KNN/runs` (tested).

## Summary (`tools/t1_ablate_core.py summarize`; reads runs/ only; writes results/t1/ablate_20261208_r760/)

- Errors: classification wrong / n, regression standardised RMSE; `ret` = retrieval only (grid unit), `rf` = + pair
  RF. Control: `ac_ret` = allcase_fix_20261206_r760 `nnknn_ac` evaluation units, `ac_rf` = insert_clean `full_eval`;
  never retrained. Split digests must agree per (task, seed).
- Primary: each arm vs the control, retrieval only and + pair RF, through `tools/t1_pair_gate.compare`: W/T/L on the
  3-seed mean (classification ties exact on integer wrong counts, regression |d| <= 1e-9), GMR arm / control (0.5/n
  classification offset; > 1 = the arm is worse), two-sided Wilcoxon over per-task mean log ratios; **Holm within
  (scope, pipeline) over the 4 arms**. Scopes: all, classification, regression, legacy, transfer (prereg groups),
  no_zebra, repr_raw (19), repr_mlp (10).
- Reference (not corrected): wknn vs knn (does a learned shared metric beat Euclidean), wknn vs nob (shared weights
  given no bias), wknn vs shw (bias given shared weights), nob vs shw; adapter gain per arm (arm_rf vs arm_ret).
- **Declared reading** (scope all, per pipeline): a removed component "earns its place" if its arm is worse than the
  control with Holm p < 0.05 and GMR > 1; "better than the control" if Holm p < 0.05 and GMR < 1; otherwise "no
  detectable difference" (29 tasks x 3 seeds; not evidence of equality). The paper sentence "the model is (not) a
  weighted kNN" follows the `wknn` rows of both pipelines; `knn` is reported as the floor. No arm is selected on
  the evaluation seeds.
- Per task: 3-seed means for every arm and pipeline (`per_task.csv`) and the learned-parameter counts
  (`parameters.csv`); retrieval diagnostics per arm. Mean ranks against the recorded baselines are **opt-in**
  (`--units <main-table dump>`, rank set `R29_F=<arm>_<pipe>`): the dump is a derived file, not runs/, so the default
  summary (phase 3) has no rank table and says so; a `--units` path that does not exist fails.
- Completeness: `summarize` writes its files but exits 2 when a unit is missing; `summary.md` then says INCOMPLETE.
- Unavailable adapter context (declared rule): when `insert_clean.run_context` could not build an arm's (or the
  control's) adapter context and recorded it as unavailable (e.g. a class missing from the case base), the `pairrf`
  job ends normally, the `+ pair RF` cell stays empty and is listed under "Unavailable adapter contexts" and in
  `completeness.csv` (status unavailable, not missing), and that task drops out of that pipeline's comparisons (the
  tasks column shows used / in scope). It does not make the summary exit 2. The retrieval-only comparisons keep it.
- Paper reading of the two pipelines: Holm is applied within each pipeline separately; a statement that combines the
  retrieval-only and + pair-RF rows has no joint correction and must say so (or be Holm-adjusted over the 8 rows).

## Running (r760; launching is reserved for the experiment-runner agent or the human)

Generated configs: `python tools/t1_ablate_core.py configs` (`--check` compares; 29 configs, 4 families each). The r760
supervisor does not know dependencies, so the job list is split into phase files (scratch, generator
`/srv/joker/tmp/nnknn-wave3/ablate/gen_jobs.py`); start a phase only after the previous one finished:

- `jobs_1.jsonl` (116): `tools/t1_grid_search.py configs/t1/ablate_20261208/<task>.yaml --only-family <family>
  --workers 1 --study ablate_20261208_r760 --out results/t1/ablate_20261208_r760/grid/<task>/<family>`.
- `jobs_2.jsonl` (348): `tools/t1_ablate_core.py pairrf --study ablate_20261208_r760 --tasks <task> --seeds <seed>
  --arms <arm>`.
- `jobs_3.jsonl` (1): `tools/t1_ablate_core.py summarize --study ablate_20261208_r760`.

Estimates (method in the generator; r760-recorded nnknn_ac fit seconds per task, adapter forest rate from accel / 3):
about 31 CPU-h training (longest job 363705 shw / wknn about 2.8 h), about 41 CPU-h adapters, peak 7 GB per job.

## Known limits (confounds to keep in the paper wording)

- One fixed candidate per arm (the control's winner): an arm might do better with its own tau or learning rate; a
  "worse than the control" result is therefore an upper bound on the arm's error, and "no detectable difference"
  already favours the simpler arm despite that.
- The plain soft kNN floor keeps the winner's tau (not tuned) and raw inputs even where the winner uses an MLP.
- Freezing G keeps the S patterns of the winner; their mean is the shared metric, so S has no meaning in `shw` / `wknn`
  beyond the initial value of the mean (F rows start at U(0, 1) for S > 1, at 1 for S = 1).
- The single fixed candidate (tau, lr, S) is the control's own winner, tuned for the full model: this biases the
  comparison towards "earns its place" (the ablated arms get no grid of their own).
- The `knn` floor's tau was tuned on learned weights (W about 0.5 for S > 1 against exactly 1 here), so its effective
  temperature differs from the winner's.
- On the 10 tasks whose winner uses representation `mlp`, `nob` / `shw` / `wknn` keep the jointly learned MLP: there
  `wknn` is a soft kNN on a learned embedding, not a weighted kNN on the inputs. The repr_raw (19) / repr_mlp (10)
  scopes separate the two readings.
- Holm runs within (scope, pipeline) over the 4 arms; see the summary rules for combined statements.
