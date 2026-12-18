# Neural CBR handoff

Branch `neural-cbr` (`neural-cbr/`): shared NN-kNN core + T1. Current scope: `tools/t1_run.py`, `tools/t1_reviewer_ui.py`, `configs/t1/`, and `tests/test_t1_*.py`.

## Where things are

**Start with [From acft to AC-Audit](reports/2026-12-17-ac-audit-handoff.md).** The handoff covers retrieval changes, the Pair-RF investigation, the default case-difference rule, and the 29-task comparison against TabPFN v2, TabM, and CatBoost.

Use the [evaluation protocol](configs/t1/ac_audit/PROTOCOL.md#evaluation-metrics) for new experiments. Read [case retrieval quality](reports/2026-12-17-ac-audit-handoff.md#case-retrieval-quality) separately from final predictive performance.

For a new query, call `model.t1.ac_audit.load_reuse(task, seed).predict(X)` with preprocessed CPU inputs. The [release protocol](configs/t1/ac_audit/PROTOCOL.md) documents the required artifacts and earlier methods. Use `load_with_data` for the retrieval-only checkpoint and split. The [manifest](configs/t1/ac_audit/selection.json) identifies each selected retriever. Feedback simulations run separately.

- Specification: Xiaomeng Ye's T1 handoff in `career-2027/03-research-architecture/implementation-handoff/` (copies, roadmap, shared contract and supporting notes in `docs/t1_spec/`).
- Results and logs: not in git. Historical results stay on the experiment host, filed by T1 handoff phase under `results/t1/<phase>/` and `logs/t1/<phase>/`; `results/README.md` maps each phase to its pilot runs, pipeline batches and documents. Every run is recorded (`--study S` is required) as a TensorBoard run unit under the shared `NN-KNN/runs/t1/S/` (curves, final metrics, predictions, records and every run's weights); summaries read only run units and write under `results/`; English reports go to `reports/`. Chinese reports stay outside Git in `NN-KNN/reports/zh/`. What each tool records, the never-retrain rules and the summaries' default outputs: `docs/T1_RUN_RECORDS.md`.
- Current status and pending gates: `docs/T1_FULL_STUDY_20261009.md`, `docs/T1_PLAN_AUDIT_20261009.md`, `docs/T1_ALIGNMENT_STATUS.md`; cross-stage progress report: `reports/NEURAL_CBR_PROGRESS_10-06.md` (later progress reports are in `reports/` too).
- Discussion notes: `docs/T1_DISCUSSION_NOTES_20261030.md` (2026-10-30 discussion; points 1-3 recorded, 4 onward deferred).
- Shared core: synced from `main`; see `docs/NNKNN_CORE.md`.

## 2026-11-21: repository layout cleanup

- Removed: `README.md`; `requirements.txt`, `requirements-latest.txt`; `verify_packages.py`; `codex/README.md`, `codex/setup.sh`, `codex/maintenance.sh` (`codex/smoke_test.py` is kept); `tools/Sync-CodexHistory.ps1`, `tools/codex-history-sync.md`; `NNKNN_AGENT_GUIDE.md` (main keeps the long guide as `docs/NNKNN_AGENT_GUIDE.md`); `.DS_Store`.
- Moved: `python_version.txt` -> `.python-version`; `handoff/` -> `reports/` (same file names).
- Decision (owner): this project has no README, CHANGELOG or LICENSE. Environments and dependencies are managed by uv only (`uv sync`, `uv run ...`); no pip, requirements files or hand-made venv. The 2026-11-21 follow-up: only `main` has `pyproject.toml`/`uv.lock`/`.python-version` (Python 3.14, shared venv `NN-KNN/.venv`); this branch's own copies were deleted. See `main/HANDOFF.md` for versions and known gaps. Dated reports written earlier still quote the old paths.

## 2026-11-22: run records (TensorBoard units)

- Every T1 entry point that trains (`t1_run` with its drivers `t1_parallel`, `t1_execute_study`, `t1_launch.ps1`; `t1_grid_search` and `t1_grid_prefill`; `t1_core_ablation`; the two pilots; the reviewer UI) took `--study S` to record each run as one unit through `model/common/tracking.py` (mandatory since 2026-11-23, see above). The legacy reference passes `run=` to `train_model` (no `legacy_best.pth`). Helpers and readers: `model/t1/records.py`.
- The readers (`t1_summarize`, `t1_encoder_report`, `t1_schedule_search`, `t1_block_accept`, `t1_freeze`, `t1_cbm_diagnostics`, `t1_confirm_report`, `t1_confirm_audit`) were made to read run-unit trees with output files byte-identical to those from the legacy result directories (legacy readers removed on 2026-11-23).
- A unit is reused only with the same config: grid and core-ablation trials hold their data definition (dataset entry and splits), source fingerprint and runtime, so grids or evaluate runs sharing a study never take each other's trials; `t1_run` units leave out the `seeds` list, so a study started per seed (`t1_parallel`, `t1_execute_study`) resumes with a plain `t1_run`, and a changed config stops the job before training. Unit paths too long for Windows are refused before training (see `docs/T1_RUN_RECORDS.md`).
- The configs keep naming their grid `selection.json` by path, as frozen (`confirm_final_20261013/` is byte-identical to its freeze); only the core-ablation config carries `grid_winners`.
- Tests: `tests/test_t1_records.py`.

## 2026-11-23: mandatory recording, summaries from run units, never retrained (owner's rules O1-O5)

- `--study S` is required by every entry point that trains or evaluates (`t1_run` and its drivers `t1_parallel`, `t1_execute_study`, `t1_launch.ps1 -Study`; `t1_grid_search` and `evaluate`; `t1_grid_prefill`, which refuses grids without a study; `t1_core_ablation`; both pilots; the reviewer UI; `codex/smoke_test.py`, copied from main). Without it: argparse error. `Runner(cfg, out, study)`, the grid and ablation `run_trial(..., study=)` and `ReviewerSession(..., run=)` raise `TypeError` without one. The file-only mode and its writers are removed (`FileSink`, `append_row`, `TrialFiles`, `legacy_trial`, the pilots' `runs/` files, the reviewer's version folders, `t1_confirm_audit --repair` and its shard audit).
- Never retrained: `t1_run` records shared training as stage units (`_core`, `_core__<arm>` with the initial adapter where a type has one, `_retrained_K<k>`, `_revise`) holding the exact objects and the RNG state; every run records `rng` and the ID counter positions `ids`. A rerun skips complete runs (restoring their RNG state and counters), loads complete stages, and neither trains nor loads a stage whose runs are all complete, so a partly rerun study equals an uninterrupted one (`tests/test_t1_never_retrain.py`, all ten experiment types). `t1_mask_joint_pilot` records its pretrained cores as stages the same way. Resume files are kept after a unit completes.
- Summaries read only run units (`records.require_unit_tree`) and default to `results/` (`records.results_dir`: `results/t1/<study>/<experiment>/` for `t1_summarize` and `t1_encoder_report`; `selection/`, `loso.json`, `test_report/` for `t1_schedule_search`; `block_accept_<command>.json`; `freeze/freeze_record.json` for `t1_freeze`, whose configs still go to the required `--out-dir`; `confirm_report/` for `t1_confirm_report`; `results/t1/<study>/core_ablation/` for `t1_core_ablation`); the pilots' default `--out` is under `results/`. No script wrote generated files into `reports/` or `docs/`.
- Review fixes (2026-11-23): the grid's `completed.json`/`evaluation.json` and the ablation's `completed.json`/`partial.json` only name their trials (status, stage, candidate or variant, seed); the core-ablation summary reads every variant row from its trial units and `t1_confirm_report` and the ablation read every baseline row from the grid's evaluation trial units (`records.grid_study`, `records.trial_row`; a grid output without a recorded study is refused by the report, gives no baselines in the ablation). The reviewer session's manifest is the unit record `session_manifest` (no `session_manifest.json`). `tests/conftest.py` gives pytest a short temp root on Windows, so the suite passes without `--basetemp`.
- Tests: `tests/test_t1_never_retrain.py`, `tests/test_t1_records.py`, `tests/test_t1_parallel.py`; test helpers `tests/t1_units.py` (fixtures written in the old file layout are recorded as units there).

## 2026-11-23 (later): identity is the configuration; Linux primary

- Owner's orders: Linux (r760, CPU) is the primary platform, g234 is no longer used for tests or runs; "comparison is by
  same configuration, not same code"; speed before bitwise identity.
- Core (from main, "Sync shared core"): `tracking.config_identity` and `PROVENANCE_KEYS`; units are compared by identity
  (config without top-level provenance keys), and units recorded earlier with `source_sha256` in their config are the
  same units (checked on copies of real r760 units of `baselines_r760`, `plan_full_r760` and `grid_bigreg_r760`).
- T1: grid and core-ablation trial configs no longer hold the source fingerprint (`run_trial`/`trial_config` lost their
  `source` argument; trial rows record the fitting process's source); `t1_grid_search` resumes a grid or evaluate output
  under any code state; `t1_grid_prefill` takes any `--grid-repo` (default: this checkout); `t1_confirm_report` no longer
  refuses mixed code; `t1_confirm_audit` no longer fails on a source that changed during a run. See
  `docs/T1_RUN_RECORDS.md`, "Identity".
- Tests: the Windows-only exact golden became Linux CPU goldens (`tests/goldens/t1_tuning_toy_linux_cpu.json`) checked
  with relative tolerance 1e-5 and equal best epochs.
- Checked on r760 (2026-11-24, code a5286e7 in a temporary worktree, run root = a copy of real units): 80 grid and 30
  evaluate trial units of `baselines_r760`, 50 `plan_full_r760` units (the `_core` stage included), 64 screen trials of
  `grid_bigreg_r760` and 4 `confirm_repro_r760` units (the `_core__tuned` stage included), all recorded by 3ab1549
  (source 281f14cc), are found complete; the matching grid, evaluate and `t1_run` commands fit nothing; a changed
  config raises `ConfigMismatchError`; a unit removed from the copy is trained again alone (old stage loaded) with the
  same row, and `t1_summarize` and the evaluate read-back give the same output over old and new units. An interrupted
  grid trial has no checkpoint: it starts again in its unit. `t1_grid_prefill` refuses a `--grid-repo` from before
  this change. The supervisor on r760 (`logs/t1par/t1_supervisor.py`) needs no change.

## History

The original mixed handoff is preserved in the pre-reorganization Git bundle at `../recovery-20261009/before-repair.bundle`. See `docs/BRANCH_ORGANIZATION.md` and `docs/REORGANIZATION_MANIFEST.json` for the 2026-10-09 split, and `results/t1/PATH_MAP.json` (on disk with the results) for the 2026-10-10 results filing.
