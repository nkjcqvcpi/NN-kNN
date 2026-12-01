"""revnoise_20261130: label-noise injection, the extra REVISE flaggers, detection metrics, the drop repair and the
NoiseRunner (tools/t1_revise_noise.py) end to end on a tiny iris core, including a rerun that trains nothing."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from model.t1.baselines import ActivationEngine, knn_shapley
from model.t1.data import T1Data
from model.t1.label_noise import inject_label_noise, noise_count
from model.t1 import revise
from model.t1 import revise_detectors as rd

REPO = Path(__file__).resolve().parents[1]
CFG_DIR = REPO / "configs" / "t1" / "revnoise_20261130"
SRC_DIR = REPO / "configs" / "t1" / "handoff_20261126" / "p1-allcase" / "allcaseF"
TASKS = ("balance", "breast_cancer", "digits", "iris", "wine", "zebra", "zebra_special", "tabarena_363614",
         "tabarena_363623", "tabarena_363626", "tabarena_363681", "tabarena_363702", "tabarena_363704",
         "tabarena_363711")


def toy_data(n=50, C=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n + 20, 2, generator=g)
    y = torch.randint(0, C, (n + 20,), generator=g)
    return T1Data("toy", "classification", X[:n], y[:n], X[n:n + 10], y[n:n + 10], X[n + 10:], y[n + 10:],
                  num_classes=C, meta={"source": "toy"})


# --------------------------------------------------------------------------- label noise


def test_inject_label_noise_is_deterministic_and_train_only():
    d = toy_data()
    y0 = d.y_train.clone()
    a = inject_label_noise(d, 0.2, 50)
    b = inject_label_noise(d, 0.2, 50)
    k = noise_count(0.2, 50)
    assert k == 10
    assert torch.equal(a.y_train, b.y_train)
    flipped = (a.y_train != y0).numpy()
    assert flipped.sum() == k
    assert np.array_equal(flipped, a.case_truth["corrupted"])
    assert a.meta["true_labels"] == y0.tolist()
    assert a.meta["label_noise"]["n_flipped"] == k and a.meta["label_noise"]["rate"] == 0.2
    assert torch.equal(d.y_train, y0) and "true_labels" not in d.meta and not d.case_truth  # input untouched
    for part in ("X_train", "X_val", "y_val", "X_test", "y_test"):
        assert torch.equal(getattr(a, part), getattr(d, part))
    assert a.y_train.dtype == y0.dtype and a.y_train.device == y0.device
    assert "true_labels" not in a.describe() and a.describe()["label_noise"]["n_flipped"] == k
    # another seed or rate draws other rows
    assert not np.array_equal(inject_label_noise(d, 0.2, 51).case_truth["corrupted"], a.case_truth["corrupted"])
    assert inject_label_noise(d, 0.1, 50).case_truth["corrupted"].sum() == noise_count(0.1, 50) == 5


def test_inject_label_noise_refuses_bad_input():
    d = toy_data()
    with pytest.raises(ValueError):
        inject_label_noise(inject_label_noise(d, 0.1, 1), 0.1, 1)  # already corrupted
    with pytest.raises(ValueError):
        inject_label_noise(d, 1.0, 1)
    reg = T1Data("r", "regression", d.X_train, d.y_train.float(), d.X_val, d.y_val.float(), d.X_test, d.y_test.float())
    with pytest.raises(ValueError):
        inject_label_noise(reg, 0.1, 1)


# --------------------------------------------------------------------------- flaggers


class FakeScores:
    def __init__(self, n, seed=0):
        rng = np.random.default_rng(seed)
        self.case_ids = np.arange(n)
        self.Q = np.round(rng.random(n), 1)  # ties on purpose
        self.B = np.round(rng.random(n), 1)
        self.evidenced = rng.random(n) > 0.3


def test_existing_four_flaggers_rank_exactly_as_revise_flag_ranking():
    n = 40
    s = FakeScores(n)
    truth = np.zeros(n, bool)
    truth[[3, 7, 21]] = True
    for method in rd.EXISTING:
        ref = revise.flag_ranking(method, s, np.random.default_rng(5), truth)
        ours = rd.ranking(rd.existing_key(method, s, np.random.default_rng(5), truth), s.case_ids)
        assert np.array_equal(ref, ours), method


def hand_engine():
    """10 cases on a line: x=0..4 labelled 0 except case 2 (mislabelled 1); x=10..14 labelled 1.
    Queries are the cases themselves, leave-one-out (self -inf). Scores -|x_q - x_c|."""
    x = np.array([0.0, 1, 2, 3, 4, 10, 11, 12, 13, 14])
    lab = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1, 1])
    Z = -np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(Z, -np.inf)
    return ActivationEngine.from_arrays(Z, lab, lab, top_k=None, num_classes=2)


def test_detector_orientation_on_hand_example():
    eng = hand_engine()
    full = np.ones(10, bool)
    loo = eng.removal_values(full, "nll")[0]
    assert np.argmin(loo) == 2 and loo[2] < 0  # removing the mislabelled case lowers the loss: lowest = suspicious
    ks = knn_shapley(eng, K=3)
    assert np.argmin(ks) == 2
    P = eng.predict(full)
    conf = P[np.arange(10), eng.y]
    assert np.argmin(conf) == 2
    truth = np.zeros(10, bool)
    truth[2] = True
    for key in (loo, ks, conf):
        m = rd.detection_metrics(key, truth, np.arange(10))
        assert m["auroc"] == 1.0 and m["ap"] == 1.0 and m["pnc"] == 1.0


def test_detection_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(3)
    truth = rng.random(200) < 0.15
    key = np.round(rng.random(200) - 0.3 * truth, 2)  # with ties
    m = rd.detection_metrics(key, truth, np.arange(200))
    assert m["auroc"] == pytest.approx(roc_auc_score(truth, -key), abs=1e-12)
    assert m["ap"] == pytest.approx(average_precision_score(truth, -key), abs=1e-12)
    order = np.lexsort((np.arange(200), key))
    assert m["pnc"] == truth[order[:truth.sum()]].mean()


def test_budget_count_and_tags():
    assert rd.budget_count(0.05, 90) == 5 and rd.budget_count(0.10, 90) == 9 and rd.budget_count(0.05, 10) == 1
    assert rd.frac_tag(0.05) == "f05" and rd.frac_tag(0.1) == "f10" and rd.frac_tag(0.125) == "f12.5"


def test_drop_repair_masks_the_flagged_cases():
    x = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    lab = np.array([0, 1, 0, 1, 1, 1])
    q = np.array([0.9, 1.1])  # both truly class 0, closest to the mislabelled case 1
    Z = -np.abs(q[:, None] - x[None, :]) * 5
    eng = ActivationEngine.from_arrays(Z, lab, np.array([0, 0]), top_k=None, num_classes=2)
    keep_all = rd.drop_metrics(eng, np.array([], dtype=np.int64), 0)
    dropped = rd.drop_metrics(eng, np.array([1, 0, 2, 3, 4, 5]), 1)
    assert keep_all["accuracy"] < 1.0 and dropped["accuracy"] == 1.0 and dropped["loss"] < keep_all["loss"]


# --------------------------------------------------------------------------- configs


def test_configs_copy_the_allcase_F_core_verbatim():
    from tools.t1_run import load_config
    from tools.t1_revise_noise import check_config
    files = sorted(CFG_DIR.glob("classification__*__n*.yaml"))
    assert len(files) == 28
    assert "exploratory, our choice, not a PI decision" in (CFG_DIR / "DECLARATION.md").read_text()
    for task in TASKS:
        src = yaml.safe_load((SRC_DIR / f"classification__{task}.yaml").read_text())
        for tag, rate in (("n10", 0.1), ("n20", 0.2)):
            raw = yaml.safe_load((CFG_DIR / f"classification__{task}__{tag}.yaml").read_text())
            for part in ("core", "core_by_dataset", "core_selection_source", "statistics", "splits"):
                assert raw[part] == src[part], (task, part)
            assert [{k: v for k, v in d.items() if k != "label_noise"} for d in raw["datasets"]] == src["datasets"]
            assert raw["datasets"][0]["label_noise"] == {"rate": rate, "salt": 20261130, "model": "uniform_other_class"}
            assert raw["revise"]["detectors"] == rd.DETECTOR_SPEC
            assert raw["experiment"] == f"revnoise_{tag}" and raw["seeds"] == [50, 51, 52]
            assert raw["torch_threads"] == 1
            cfg = load_config(CFG_DIR / f"classification__{task}__{tag}.yaml")
            check_config(cfg)
            src_full = load_config(SRC_DIR / f"classification__{task}.yaml")
            assert cfg["core"] == src_full["core"]  # same base, same merged core


def test_check_config_requires_the_detector_spec_and_the_salt():
    from tools.t1_run import load_config
    from tools.t1_revise_noise import check_config
    base = load_config(CFG_DIR / "classification__iris__n10.yaml")
    check_config(base)
    import copy
    for mutate in (lambda c: c["revise"].pop("detectors"),
                   lambda c: c["revise"]["detectors"].update(spec_version=2),
                   lambda c: c["revise"]["detectors"].update(distance="euclidean_mm"),
                   lambda c: c["revise"]["detectors"].update(raw_k=0),
                   lambda c: c["revise"]["detectors"].update(extra=1),
                   lambda c: c["datasets"][0]["label_noise"].pop("salt"),
                   lambda c: c["datasets"][0]["label_noise"].update(model="pair_flip")):
        c = copy.deepcopy(base)
        mutate(c)
        with pytest.raises(ValueError):
            check_config(c)


def test_raw_distances_are_exact_so_ties_fall_to_the_case_id():
    """Two cases at c + v and c - v are exactly as far from c; the matmul expansion of cdist can order them by
    rounding noise, neg_distances must not (equal values, then the lower case id first in KNN-Shapley's order)."""
    rng = np.random.default_rng(0)
    unequal_mm = 0
    for _ in range(200):
        c = rng.normal(size=(1, 7)) * 3
        v = rng.normal(size=(1, 7))
        X = torch.as_tensor(np.vstack([c + v, c - v]))
        q = torch.as_tensor(c)
        d = rd.neg_distances(q, X, False)
        assert d[0, 0] == d[0, 1]
        mm = torch.cdist(q, X, compute_mode="use_mm_for_euclid_dist").numpy()
        unequal_mm += int(mm[0, 0] != mm[0, 1])
    assert unequal_mm > 0  # the case the fix is about does occur with the matmul path
    Xc = torch.as_tensor(rng.normal(size=(30, 5)))
    exact = np.sqrt(((Xc.numpy()[:, None] - Xc.numpy()[None]) ** 2).sum(-1))
    got = -rd.neg_distances(Xc, Xc, True)
    off = ~np.eye(30, dtype=bool)
    assert np.abs(got[off] - exact[off]).max() < 1e-11 and np.all(np.isinf(got[~off]))


# --------------------------------------------------------------------------- runner end to end


def tiny_cfg():
    from tools.t1_run import load_config
    cfg = load_config(CFG_DIR / "classification__iris__n20.yaml")
    cfg["core"].update(epochs=3, patience=3, batch_size=8)
    cfg["core_by_dataset"]["classification__iris"].update(batch_size=8)
    cfg["datasets"][0]["max_train"] = 40
    cfg["revise"].update(methods=["bias_only", "random", "oracle", "knn_shapley", "self_confidence"],
                         retrain_epochs=2)
    cfg["seeds"] = [50]
    return cfg


def test_noise_runner_end_to_end_and_never_retrained(tmp_path, monkeypatch):
    from model.common.tracking import load_run
    from model.t1 import records
    import tools.t1_revise_noise as trn
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    cfg = tiny_cfg()
    trn.check_config(cfg)
    ds = cfg["datasets"][0]
    runner = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_t")
    data = runner.data_for(ds, 50)
    clean = trn.Runner.data_for(runner, ds, 50)
    assert torch.equal(data.y_val, clean.y_val) and torch.equal(data.y_test, clean.y_test)
    assert int((data.y_train != clean.y_train).sum()) == noise_count(0.2, 40) == data.case_truth["corrupted"].sum()
    runner.check_recorded(ds, 50)
    runner.run_revise(ds, 50)
    tree = records.unit_tree("smoke_t", "revnoise_n20", "iris")
    labels = sorted(p.name for p in tree.iterdir())
    assert labels == sorted(["_core", "_revise"] + [f"{m}_{f}" for m in cfg["revise"]["methods"] for f in ("f05", "f10")])
    rows = {}
    for lab in labels:
        unit = load_run(tree / lab / "s50", arrays=False)
        assert unit.info.status == "complete"
        if not lab.startswith("_"):
            rows[lab] = records.record(unit, "row")
    r = rows["oracle_f10"]
    assert r["review_budget"] == 4 and r["review_budget_frac"] == 0.1 and r["n_noisy"] == 8
    assert r["precision_at_budget"] == 1.0 and r["detect_auroc"] == 1.0 and r["corrections"] == 4
    for lab, row in rows.items():
        for k in ("detect_auroc", "detect_ap", "precision_at_noisecount", "test_M1drop_accuracy", "test_M0_accuracy_pre",
                  "test_M1_accuracy_pre", "test_M2_accuracy_pre", "test_MC_accuracy_pre", "det_knn_shapley_raw_auroc",
                  "det_loo_value_valref_auroc"):
            assert isinstance(row[k], float), (lab, k)
        assert abs(row["test_engine_full_accuracy"] - row["test_M0_accuracy_pre"]) < 1e-6
        assert row["det_bias_only_auroc"] == rows["random_f05"]["det_bias_only_auroc"]
    # a rerun trains, scores and records nothing
    calls = {"core": 0, "ablation": 0, "finish": 0}
    monkeypatch.setattr(trn.NoiseRunner, "trained_core", lambda *a, **k: calls.__setitem__("core", 1) or None)
    monkeypatch.setattr(trn, "noise_flagging_ablation", lambda *a, **k: calls.__setitem__("ablation", 1) or [])
    monkeypatch.setattr(trn.NoiseRunner, "_finish", lambda *a, **k: calls.__setitem__("finish", 1))
    again = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_t")
    again.check_recorded(ds, 50)
    again.run_revise(ds, 50)
    assert calls == {"core": 0, "ablation": 0, "finish": 0}


def test_summary_reads_the_units(tmp_path, monkeypatch):
    import argparse
    import json
    import tools.t1_revise_noise as trn
    import tools.t1_revnoise_summary as summ
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    cfg = tiny_cfg()
    cfg["revise"]["methods"] = ["bias_only", "random"]
    runner = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_s")
    runner.run_revise(cfg["datasets"][0], 50)
    out = tmp_path / "sum"
    summ.dump(argparse.Namespace(studies=["smoke_s"], out=str(out / "units.jsonl"), workers=1))
    lines = [json.loads(x) for x in (out / "units.jsonl").read_text().splitlines()]
    assert len(lines) == 6 and all(x["status"] == "complete" for x in lines)
    summ.summarize(argparse.Namespace(dump=str(out / "units.jsonl"), out=str(out)))
    text = (out / "tables.md").read_text()
    assert "Table 1" in text and "Table 2" in text and "knn_shapley_raw" in text
    import pandas as pd
    assert pd.read_csv(out / "checks.csv").valid.all()
    # one condition unit whose detection field disagrees with its siblings: that (rate, task, seed) is excluded
    lines = [json.loads(x) for x in (out / "units.jsonl").read_text().splitlines()]
    hit = next(x for x in lines if "row" in x)
    hit["row"]["det_bias_only_auroc"] += 0.01
    (out / "bad.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    summ.summarize(argparse.Namespace(dump=str(out / "bad.jsonl"), out=str(out / "bad")))
    assert not pd.read_csv(out / "bad" / "checks.csv").valid.any()
    assert "No valid condition unit" in (out / "bad" / "tables.md").read_text()


def _jia(labels_in_order, y, K):
    """Jia et al. 2019 Theorem 1 for one query, cases already in distance order."""
    N = len(labels_in_order)
    m = (labels_in_order == y).astype(float)
    s = np.zeros(N)
    s[N - 1] = m[N - 1] / N
    for i in range(N - 2, -1, -1):
        s[i] = s[i + 1] + (m[i] - m[i + 1]) / K * min(K, i + 1) / (i + 1)
    return s


def test_detector_keys_match_brute_force_on_a_tiny_real_core(tmp_path):
    """detector_keys' wiring (queries, self-exclusion, which labels, K) against independent brute-force code."""
    import tools.t1_revise_noise as trn
    from model.t1.baselines import ActivationEngine
    cfg = tiny_cfg()
    ds = cfg["datasets"][0]
    runner = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_bf")
    data = runner.data_for(ds, 50)
    model, cc, _ = runner.trained_core(data, 50)
    truth = np.asarray(data.case_truth["corrupted"], bool)
    n = len(data.y_train)
    yn = data.y_train.numpy().astype(int)
    yv = data.y_val.numpy().astype(int)
    s = FakeScores(n)
    raw_k = cfg["revise"]["detectors"]["raw_k"]
    keys, _ = rd.detector_keys(model, data, s, 50, truth, raw_k=raw_k)
    assert set(keys) == set(rd.ALL_DETECTORS)
    X = data.X_train.double().numpy()
    Xv = data.X_val.double().numpy()

    def raw_shap(Xq, yq, exclude_self):
        vals = np.zeros(n)
        for q in range(len(Xq)):
            d = np.round(np.sqrt(((X - Xq[q]) ** 2).sum(1)), 12)
            cand = np.arange(n) if not exclude_self else np.delete(np.arange(n), q)
            order = cand[np.lexsort((cand, d[cand]))]
            vals[order] += _jia(yn[order], yq[q], raw_k)
        return vals / len(Xq)
    assert np.abs(raw_shap(X, yn, True) - keys["knn_shapley_raw"]).max() < 1e-12
    assert np.abs(raw_shap(Xv, yv, False) - keys["knn_shapley_raw_valref"]).max() < 1e-12
    # self-confidence from the model's own retrieval, self slot excluded
    with torch.no_grad():
        r = model.retrieve(data.X_train, exclude_identical=False, query_case_ids=torch.arange(n))
    W = r["weights"].double().numpy()
    assert np.abs(W[np.arange(n), np.arange(n)]).max() == 0.0
    labs = model.labels[:n].float().view(n, -1).double().numpy()
    assert np.array_equal(labs.argmax(1), yn)  # the memory holds the noisy labels
    P = W @ labs
    P = P / P.sum(1, keepdims=True)
    assert np.abs(P[np.arange(n), yn] - keys["self_confidence"]).max() < 1e-6
    # LOO value by masking each case and re-predicting (train LOO queries; clean validation queries for valref)
    eng = ActivationEngine(model, data.X_train, data.y_train, query_case_ids=torch.arange(n))
    ev = ActivationEngine(model, data.X_val, data.y_val)
    full = np.ones(n, bool)
    for e, y, name in ((eng, yn, "loo_value"), (ev, yv, "loo_value_valref")):
        nll = lambda mask: -np.log(np.clip(e.predict(mask)[np.arange(len(y)), y], 1e-8, None))
        base = nll(full)
        loo = np.array([(nll(np.arange(n) != c) - base).mean() for c in range(n)])
        assert np.abs(loo - keys[name]).max() < 1e-10, name
    # learned KNN-Shapley: the core's scores, K = the core's top_k, self excluded, noisy labels
    K = cc.top_k
    for e, y, name, excl in ((eng, yn, "knn_shapley", True), (ev, yv, "knn_shapley_valref", False)):
        vals = np.zeros(n)
        for q in range(len(y)):
            cand = np.delete(np.arange(n), q) if excl else np.arange(n)
            order = cand[np.lexsort((cand, -e.Z[q, cand]))]
            vals[order] += _jia(yn[order], y[q], K)
        assert np.abs(vals / len(y) - keys[name]).max() < 1e-12, name


def test_partial_resume_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    """Killed after some condition units: the rerun loads _core/_revise, finishes the rest, and every row equals an
    uninterrupted run's."""
    from model.common.tracking import load_run
    from model.t1 import records
    import tools.t1_revise_noise as trn
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    cfg = tiny_cfg()
    cfg["revise"]["methods"] = ["bias_only", "random", "knn_shapley"]
    ds = cfg["datasets"][0]

    def rows(study):
        tree = records.unit_tree(study, "revnoise_n20", "iris")
        return {p.name: records.record(load_run(p / "s50", arrays=False), "row")
                for p in sorted(tree.iterdir()) if not p.name.startswith("_")}
    torch.manual_seed(0)
    r = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_full")
    r.check_recorded(ds, 50)
    r.run_revise(ds, 50)
    full = rows("smoke_full")
    orig = trn.Runner.finish
    count = {"n": 0}

    def killed(self, **kw):
        count["n"] += 1
        if count["n"] == 3:
            raise KeyboardInterrupt("simulated kill")
        return orig(self, **kw)
    torch.manual_seed(0)
    monkeypatch.setattr(trn.NoiseRunner, "finish", killed)
    with pytest.raises(KeyboardInterrupt):
        trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_part").run_revise(ds, 50)
    monkeypatch.setattr(trn.NoiseRunner, "finish", orig)
    assert len(rows("smoke_part")) == 2
    calls = {"core": 0}
    real_core = trn.NoiseRunner.trained_core
    monkeypatch.setattr(trn.NoiseRunner, "trained_core",
                        lambda *a, **k: calls.__setitem__("core", 1) or real_core(*a, **k))
    torch.manual_seed(123)  # another process state: the resumed units must not depend on it
    again = trn.NoiseRunner(cfg, tmp_path / "inp", "smoke_part")
    again.check_recorded(ds, 50)
    again.run_revise(ds, 50)
    assert calls["core"] == 0  # the core stage was loaded, not retrained
    part = rows("smoke_part")
    assert set(part) == set(full)
    diffs = []
    for lab in full:
        for k, v in full[lab].items():
            if k == "run_id" or "run_id" in k:
                continue
            w = part[lab].get(k)
            same = (v == w) or (isinstance(v, float) and isinstance(w, float) and v != v and w != w)
            if not same:
                diffs.append((lab, k))
    assert not diffs, diffs[:10]
