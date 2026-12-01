"""Gated pair-RF adaptation (model/t1/pair_gate.py, tools/t1_pair_gate.py). Exploratory, our choice, not a PI decision.

Run (from the worktree root):
../main/.venv/bin/python -m pytest tests/test_t1_pair_gate.py --basetemp /var/tmp/pg/pt
"""
import csv
import itertools

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from model.common import tracking
from model.t1 import allcase_pair_adapter as adapter
from model.t1 import pair_gate as pg
from model.t1.alternative_adaptation import retrieved_pairs
from model.t1.data import T1Data
from model.t1.pairwise_adaptation import pair_features


class FakeRetrieval:
    """Dense softmax retrieval over all training cases (as in tests/test_t1_allcase_pair_rf.py)."""

    def __init__(self, X, labels, tau=2.):
        self.cases, self.labels, self.tau = X, labels, tau
        self.case_ids = torch.arange(len(X))

    def eval(self):
        return self

    def requires_grad_(self, flag):
        return self

    def state_dict(self):
        return {"cases": self.cases}

    def retrieve(self, x, exclude_identical=False, query_case_ids=None):
        score = -torch.cdist(x, self.cases).square() / self.tau
        if query_case_ids is not None:
            score[torch.arange(len(x)), query_case_ids] = -torch.inf
        w = torch.softmax(score, 1)
        return dict(weights=w, case_indices=torch.arange(len(self.cases)), query_features=x, case_features=self.cases)


def fake(kind, n=60, d=3, seed=0, n_val=24, n_test=20):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n + n_val + n_test, d, generator=g)
    if kind == "classification":
        y = (X[:, 0] > 0).long() + (X[:, 1] > .5).long()
        labels = torch.nn.functional.one_hot(y[:n], 3).float()
    else:
        y = X[:, 0] - .5 * X[:, 1] ** 2 + .1 * torch.randn(len(X), generator=g)
        labels = y[:n, None].clone()
    s = (slice(0, n), slice(n, n + n_val), slice(n + n_val, None))
    data = T1Data("fake", kind, X[s[0]], y[s[0]], X[s[1]], y[s[1]], X[s[2]], y[s[2]],
                  num_classes=3 if kind == "classification" else None)
    data.meta["split_indices"] = dict(train=list(range(n)), validation=list(range(n, n + n_val)),
                                      test=list(range(n + n_val, len(X))))
    return FakeRetrieval(X[s[0]], labels), data


def full_W(model, data):
    ids = torch.arange(len(data.X_train))
    return model.retrieve(data.X_train, query_case_ids=ids)["weights"].numpy().astype(np.float32)


def forest_on(context, pairs, seed=0):
    x = np.concatenate((pair_features(pairs["a"], pairs["b"]), pair_features(pairs["b"], pairs["a"])))
    y = pairs["target"].reshape(-1)
    w = np.concatenate((pairs["weight"], pairs["weight"])) / 2
    if context["task_type"] == "classification":
        return RandomForestClassifier(8, max_depth=4, random_state=seed, min_samples_leaf=2).fit(
            x, np.concatenate((y, y)).astype(int), sample_weight=w)
    return RandomForestRegressor(8, max_depth=4, random_state=seed, min_samples_leaf=2).fit(
        x, np.concatenate((y, -y)), sample_weight=w)


def setup(kind, K=5, seed=0):
    model, data = fake(kind, seed=seed)
    context = adapter.build_context(model, data, K)
    context["core_hash"] = tracking.state_digest(model.state_dict())
    from tools.t1_allcase_pair_rf import split_sha256
    context["split_indices_sha256"] = split_sha256(data.meta["split_indices"])
    return model, data, context


def fold_models_of(context, W, folds, K):
    parts = [pg.fold_parts(context, W, folds, k, K) for k in range(pg.N_FOLDS)]
    models = []
    for forest_part, _ in parts:
        pairs = pg.part_pairs(context, forest_part)
        models.append((forest_on(context, pairs), pairs))
    return models, [h for _, h in parts]


# ----------------------------------------------------------------------------- identities


@pytest.mark.parametrize("kind", ["classification", "regression"])
@pytest.mark.parametrize("mode", adapter.MODES)
def test_all_open_is_ungated_and_all_closed_is_retrieval(kind, mode):
    _, _, context = setup(kind)
    pairs = retrieved_pairs(context)
    forest = forest_on(context, pairs)
    for split in ("val", "test"):
        part = context[split]
        prop = pg.proposals(forest, context, part, pairs)
        dec = pg.decompose(context, part, prop["values"], mode)
        ungated = adapter.predict_modes(forest, context, part)[mode]
        n, k = dec["c"].shape[:2]
        np.testing.assert_allclose(pg.combine(dec["base"], dec["c"], np.ones((n, k)), kind), ungated, atol=1e-12)
        np.testing.assert_allclose(pg.combine(dec["base"], dec["c"], np.ones(n), kind), ungated, atol=1e-12)
        retrieval = part["p0_all"] if mode == "res" else part["p0"]
        np.testing.assert_allclose(pg.combine(dec["base"], dec["c"], np.zeros((n, k)), kind), retrieval, atol=1e-12)
        assert pg.check_identities(dec["base"], dec["c"], ungated, kind) < 1e-12
        with pytest.raises(AssertionError, match="all-open"):
            pg.check_identities(dec["base"], dec["c"], ungated + 1e-3, kind)
        # a closed gate keeps that case's solution with its weight: closing case 0 only removes c_0
        g = np.ones((n, k))
        g[:, 0] = 0
        if kind == "regression":
            np.testing.assert_allclose(pg.combine(dec["base"], dec["c"], g, kind), ungated - dec["c"][:, 0], atol=1e-12)
        # per-tree mean equals the forest output used by the rule; leaf support is positive
        assert np.all(prop["support_rows"] >= 1) and np.all(prop["support_distinct"] >= 1)
        assert np.all((prop["agree"] >= 0) & (prop["agree"] <= 1))


# ----------------------------------------------------------------------------- cross-fitting


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_crossfit_excludes_held_out_rows_from_query_and_anchor_roles(kind):
    model, data, context = setup(kind)
    W = full_W(model, data)
    K = context["K"]
    # with every case allowed the restricted retrieval is the tool's own top K, and its pairs Heuzi's pairs
    everything = pg.restricted_part(context, W, np.arange(len(W)), np.ones(len(W), bool), K)
    assert np.array_equal(everything["indices"], context["train"]["indices"])
    assert np.array_equal(everything["w_raw"], context["train"]["w_raw"])
    ref, got = retrieved_pairs(context), pg.part_pairs(context, pg.full_part(context))
    assert sorted(ref) == sorted(got) and all(np.array_equal(ref[k], got[k]) for k in ref)
    folds = pg.assign_folds(len(W), pg.N_FOLDS, seed=50)
    assert np.array_equal(folds, pg.assign_folds(len(W), pg.N_FOLDS, seed=50))
    assert np.bincount(folds).tolist() == [len(W) // pg.N_FOLDS] * pg.N_FOLDS
    seen = []
    for k in range(pg.N_FOLDS):
        forest_part, held = pg.fold_parts(context, W, folds, k, K)
        held_rows = set(np.flatnonzero(folds == k))
        pairs = pg.part_pairs(context, forest_part)
        assert not held_rows & set(pairs["query_index"].tolist())
        assert not held_rows & set(pairs["case_index"].tolist())
        assert not held_rows & set(forest_part["query_ids"].tolist())
        assert set(held["query_ids"].tolist()) == held_rows
        assert np.all(folds[held["indices"]] != k)          # a held-out query never retrieves a same-fold anchor
        assert not np.any(held["indices"] == held["query_ids"][:, None])
        np.testing.assert_allclose(held["weights"].sum(1), 1., atol=1e-12)
        # its weights are the recorded all-case weights of the kept cases, renormalised
        np.testing.assert_array_equal(held["w_raw"], W[held["query_ids"][:, None], held["indices"]].astype(np.float64))
        np.testing.assert_array_equal(held["p0_all"], context["train"]["p0_all"][held["query_ids"]])
        seen += held["query_ids"].tolist()
    assert sorted(seen) == list(range(len(W)))


# ----------------------------------------------------------------------------- local expectation gradient


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_local_expectation_gradient_matches_brute_force_expectation(kind):
    rng = np.random.default_rng(3)
    C = 3 if kind == "classification" else 1
    if kind == "classification":
        base = torch.tensor([[.5, .3, .2]], dtype=torch.float64)
        c = torch.tensor(rng.normal(0, .05, (1, 3, C)), dtype=torch.float64)
        c = c - c.mean(-1, keepdim=True)
        target = torch.tensor([1.])
    else:
        base = torch.tensor([[.2]], dtype=torch.float64)
        c = torch.tensor(rng.normal(0, .5, (1, 3, C)), dtype=torch.float64)
        target = torch.tensor([.7])
    p = torch.tensor([[.3, .6, .8]], dtype=torch.float64, requires_grad=True)
    # exact expected final-query loss over the 8 gate configurations
    exact = 0
    for z in itertools.product((0., 1.), repeat=3):
        z = torch.tensor([z], dtype=torch.float64)
        prob = (p * z + (1 - p) * (1 - z)).prod()
        exact = exact + prob * pg.torch_loss(base + (z[..., None] * c).sum(1), target, kind).sum()
    (want,) = torch.autograd.grad(exact, p)
    # expectation (over the same 8 configurations) of the surrogate's gradient at the sampled z
    got = torch.zeros_like(p)
    for z in itertools.product((0., 1.), repeat=3):
        z = torch.tensor([z], dtype=torch.float64)
        prob = float((p * z + (1 - p) * (1 - z)).prod().detach())
        surrogate, _ = pg.local_expectation_surrogate(p, z, base, c, target, kind)
        (g,) = torch.autograd.grad(surrogate, p)
        got += prob * g
    torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-10)
    # per sample, the surrogate gradient of case i is C_on_i - C_off_i with the others held fixed
    z = torch.tensor([[1., 0., 1.]], dtype=torch.float64)
    surrogate, sampled = pg.local_expectation_surrogate(p, z, base, c, target, kind)
    (g,) = torch.autograd.grad(surrogate, p)
    for i in range(3):
        on, off = z.clone(), z.clone()
        on[0, i], off[0, i] = 1, 0
        expect = (pg.torch_loss(base + (on[..., None] * c).sum(1), target, kind)
                  - pg.torch_loss(base + (off[..., None] * c).sum(1), target, kind))
        assert float(g[0, i]) == pytest.approx(float(expect), abs=1e-12)
    assert float(sampled) == pytest.approx(float(pg.torch_loss(base + (z[..., None] * c).sum(1), target, kind)))


# ----------------------------------------------------------------------------- selection on validation only


class StubRun:
    def __init__(self, events):
        self.events, self.steps = events, 0

    def log_record(self, name, obj):
        self.events.append(("record", name))

    def log_step(self, step, values):
        self.steps += 1

    def save_state(self, name, obj):
        self.events.append(("state", name))


def pipeline(kind, *, epochs=6, test_target=None, seed=50, mode="res", pair_digest=None):
    model, data, context = setup(kind)
    W = full_W(model, data)
    folds = pg.assign_folds(len(W), pg.N_FOLDS, seed)
    fold_models, held = fold_models_of(context, W, folds, context["K"])
    forest = forest_on(context, retrieved_pairs(context))
    events = []
    target = context["test"]["target"] if test_target is None else test_target
    withheld = dict(context, test={k: v for k, v in context["test"].items() if k != "target"})

    def reveal():
        events.append(("reveal", "test"))
        return target
    from tools import t1_pair_gate as driver
    out = driver.fit_and_score(withheld, forest, mode, fold_models, held, seed=seed, run=StubRun(events),
                               reveal_test=reveal, epochs=epochs, pair_digest=pair_digest)
    return out, events, context, (forest, fold_models, held)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_selection_is_recorded_before_test_targets_are_revealed(kind):
    out, events, context, (forest, fold_models, held) = pipeline(kind)
    assert events.index(("record", "selection")) < events.index(("reveal", "test"))
    assert events.count(("reveal", "test")) == 1
    from tools import t1_pair_gate as driver
    with pytest.raises(AssertionError, match="withheld"):  # a context that still carries test targets is refused
        driver.fit_and_score(context, forest, "res", fold_models, held, seed=50, run=StubRun([]),
                             reveal_test=lambda: None, epochs=2)
    # changing the test targets changes nothing that was selected or decided by a non-oracle variant
    other = np.asarray(context["test"]["target"]).copy()
    other = (other + 1) % 3 if kind == "classification" else other[::-1] + 5.
    out2, _, _, _ = pipeline(kind, test_target=other)
    for name in pg.LEARNED:
        assert out["selection"][name]["selected_epoch"] == out2["selection"][name]["selected_epoch"]
    assert out["selection"]["agree_gate"]["chosen"] == out2["selection"]["agree_gate"]["chosen"]
    for name in ("ungated", "closed", "query_gate", "pair_gate", "agree_gate"):
        assert np.array_equal(out["decisions"][name], out2["decisions"][name])
        assert np.array_equal(out["predictions"][name], out2["predictions"][name])
    rows = {r["variant"]: r for r in out["rows"]}
    assert set(rows) == {pg.RETRIEVAL, *pg.VARIANTS}
    assert rows["ungated"]["open_rate"] == 1. and rows["closed"]["open_rate"] == 0.
    assert rows["closed"]["applied_rate"] == 0. and rows["closed"]["wrong_direction_all"] == 0.


@pytest.mark.parametrize("kind", ["classification", "regression"])
@pytest.mark.parametrize("mode", adapter.MODES)
def test_retrieval_row_is_retrieval_only_and_closed_is_the_mode_base(kind, mode):
    from model.t1.pairwise_adaptation import metrics
    out, _, context, _ = pipeline(kind, epochs=2, mode=mode)
    rows = {r["variant"]: r for r in out["rows"]}
    part = context["test"]
    # the pair-RF tool's test_retrieval_error is metrics(p0_all)["error"]
    assert rows[pg.RETRIEVAL]["test_error"] == metrics(part["p0_all"], part["target"], kind)["error"]
    assert rows[pg.RETRIEVAL]["n"] == len(part["target"])
    assert np.array_equal(out["predictions"][pg.RETRIEVAL], part["p0_all"])
    if kind == "classification":
        assert rows[pg.RETRIEVAL]["wrong"] == int((part["p0_all"].argmax(1) != part["target"]).sum())
        assert "test_log_loss" in rows[pg.RETRIEVAL]
    if mode == "res":
        np.testing.assert_allclose(out["predictions"]["closed"], out["predictions"][pg.RETRIEVAL], atol=1e-12)
        assert rows["closed"]["test_error"] == rows[pg.RETRIEVAL]["test_error"]
        # classification p0_all is float32 arithmetic summing to 1 +- 1e-7; the rule renormalises it again
        assert rows["closed"]["test_task_loss"] == pytest.approx(rows[pg.RETRIEVAL]["test_task_loss"], abs=1e-6)
    else:
        np.testing.assert_allclose(out["predictions"]["closed"], part["p0"], atol=1e-12)
        assert not np.allclose(out["predictions"]["closed"], out["predictions"][pg.RETRIEVAL])
        assert rows["closed"]["test_task_loss"] != pytest.approx(rows[pg.RETRIEVAL]["test_task_loss"])


def test_recorded_pair_digest_is_checked():
    with pytest.raises(AssertionError, match="recorded pairs"):
        pipeline("regression", epochs=1, pair_digest="0" * 64)


def test_checkpoint_is_the_lowest_validation_hard_loss():
    out, _, _, _ = pipeline("regression", epochs=8)
    for name in pg.LEARNED:
        history = out["selection"][name]["history"]
        losses = [h["val_hard_loss"] for h in history]
        assert out["selection"][name]["selected_epoch"] == 1 + int(np.argmin(losses))
        assert out["selection"][name]["val_hard_loss"] == min(losses)
        assert {"surrogate", "sampled_loss", "train_hard_loss", "val_hard_loss"} <= set(history[0])


def test_determinism_under_seed():
    a, _, _, _ = pipeline("classification", epochs=4)
    b, _, _, _ = pipeline("classification", epochs=4)
    for name in pg.VARIANTS:
        assert np.array_equal(a["predictions"][name], b["predictions"][name])
    assert a["selection"]["pair_gate"]["history"] == b["selection"]["pair_gate"]["history"]
    c, _, _, _ = pipeline("classification", epochs=4, seed=51)
    assert c["selection"]["pair_gate"]["history"] != a["selection"]["pair_gate"]["history"]


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_agree_threshold_is_chosen_on_validation(kind):
    rng = np.random.default_rng(0)
    n, k = 50, 4
    if kind == "classification":
        base = rng.dirichlet(np.ones(3), n)
        c = rng.normal(0, .02, (n, k, 3))
        c -= c.mean(-1, keepdims=True)
        target = rng.integers(0, 3, n)
    else:
        base = rng.normal(size=(n, 1))
        c = rng.normal(0, .3, (n, k, 1))
        target = rng.normal(size=n)
    agree = rng.choice([.4, .55, .65, .75, .85, .95, 1.], (n, k))
    val = dict(base=base, c=c, agree=agree, target=target)
    chosen, options = pg.choose_agree_threshold(val, kind)
    losses = {t: pg.query_loss(pg.combine(base, c, pg.agree_gates(agree, t), kind), target, kind).mean()
              for t in pg.AGREE_THRESHOLDS}
    assert chosen["threshold"] == min(losses, key=lambda t: (losses[t], t))
    assert [o["threshold"] for o in options] == list(pg.AGREE_THRESHOLDS)
    # the choice is a function of the validation set: making the gated corrections perfect selects threshold 1
    perfect = dict(val, target=None)
    if kind == "regression":
        on = agree >= 1.
        perfect["target"] = (base + (on[..., None] * c).sum(1))[:, 0]
        assert pg.choose_agree_threshold(perfect, kind)[0]["threshold"] == 1.


# ----------------------------------------------------------------------------- oracles


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_oracles_never_worse_than_ungated_or_closed(kind):
    rng = np.random.default_rng(1)
    n, k = 200, 6
    if kind == "classification":
        base = rng.dirichlet(np.ones(3), n)
        s = np.eye(3)[rng.integers(0, 3, (n, k))]
        a = rng.dirichlet(np.ones(3), (n, k))
        c = .1 * (a - s)
        target = rng.integers(0, 3, n)
    else:
        base = rng.normal(size=(n, 1))
        c = rng.normal(0, .3, (n, k, 1))
        target = rng.normal(size=n)
    loss = lambda g: pg.query_loss(pg.combine(base, c, g, kind), target, kind)  # noqa: E731
    opened, closed = loss(np.ones((n, k))), loss(np.zeros((n, k)))
    for gate in (pg.oracle_query_gates(base, c, target, kind), pg.oracle_pair_gates(base, c, target, kind)):
        got = loss(gate)
        assert np.all(got <= np.minimum(opened, closed) + 1e-12)
    assert loss(pg.oracle_pair_gates(base, c, target, kind)).sum() <= loss(pg.oracle_query_gates(base, c, target, kind)).sum() + 1e-9


# ----------------------------------------------------------------------------- summary tie rules


def test_summary_tie_rules():
    from tools import t1_pair_gate as driver
    kind_of = lambda t: t.split("__")[0]  # noqa: E731
    seeds = (50, 51, 52)

    def cell(err, wrong=None, n=100):
        return {s: dict(test_error=e, wrong=w, n=n) for s, e, w in zip(seeds, err, wrong or [None] * 3)}
    cells = {
        # classification: float errors differ by rounding but the integer wrong counts are equal -> tie
        ("A", "classification__x"): cell([.1, .2 + 3e-8, .3], [10, 20, 30]),
        ("B", "classification__x"): cell([.1, .2, .3], [10, 20, 30]),
        # classification: one wrong fewer in total -> win, however small
        ("A", "classification__y"): cell([.1, .2, .3], [10, 19, 30]),
        ("B", "classification__y"): cell([.1, .2, .3], [10, 20, 30]),
        # regression: |d| <= 1e-9 tie, larger d decides
        ("A", "regression__t"): cell([.5 + 5e-10, .5, .5]),
        ("B", "regression__t"): cell([.5, .5, .5]),
        ("A", "regression__l"): cell([.5 + 6e-9, .5, .5]),
        ("B", "regression__l"): cell([.5, .5, .5]),
    }
    r = driver.compare(cells, kind_of, "A", "B", ["classification__x", "classification__y", "regression__t",
                                                   "regression__l"], seeds)
    res = {p["task"]: p["result"] for p in r["per_task"]}
    assert res == {"classification__x": "tie", "classification__y": "win", "regression__t": "tie",
                   "regression__l": "loss"}
    assert r["wtl"] == "1/2/1"


# ----------------------------------------------------------------------------- recomputed retrieval parity


class NoisyRetrieval(FakeRetrieval):
    """Weights with a relative perturbation, as a float32 recomputation on another CPU family gives."""

    def __init__(self, base, rel, seed=0):
        super().__init__(base.cases, base.labels, base.tau)
        self.rel, self.gen = rel, torch.Generator().manual_seed(seed)

    def retrieve(self, x, **kw):
        out = super().retrieve(x, **kw)
        noise = 1 + self.rel * (2 * torch.rand(out["weights"].shape, generator=self.gen) - 1)
        return dict(out, weights=out["weights"] * noise)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_recomputed_weights_bit_exact_on_the_same_host(kind):
    from tools import t1_pair_gate as driver
    model, data, context = setup(kind, K=10)
    W, parity = driver.weights_of(model, data, context)
    assert np.array_equal(W, full_W(model, data))  # the write of the recorded top K is a no-op
    assert parity["rows_bit_exact"] == parity["n"] == parity["rows_same_topk_order"] and parity["max_abs_diff"] == 0


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_float_noise_is_accepted_and_the_recorded_topk_is_used(kind):
    from tools import t1_pair_gate as driver
    base, data, context = setup(kind, K=10)
    W, parity = driver.weights_of(NoisyRetrieval(base, 5e-6), data, context)
    assert parity["weights_ok"] and parity["rows_bit_exact"] < parity["n"] and 0 < parity["max_abs_diff"] < 1e-5
    rows = np.arange(len(W))[:, None]
    ci = context["train"]["indices"]
    assert np.array_equal(W[rows, ci].astype(np.float64), context["train"]["w_raw"])  # recorded values written in
    # outside the recorded top K W is the recomputed matrix
    exact = full_W(base, data)
    mask = np.ones_like(W, bool)
    mask[rows, ci] = False
    assert np.allclose(W[mask], exact[mask], rtol=1e-5, atol=0) and not np.array_equal(W[mask], exact[mask])
    # with every case allowed the restricted retrieval is exactly the recorded top K (indices, weights, total)
    part = pg.restricted_part(context, W, np.arange(len(W)), np.ones(len(W), bool), context["K"])
    for key in ("indices", "w_raw", "total", "weights", "p0_all"):
        assert np.array_equal(part[key], context["train"][key]), key


def test_real_retrieval_differences_are_rejected():
    from tools import t1_pair_gate as driver
    base, data, context = setup("regression", K=10)
    with pytest.raises(AssertionError, match="beyond float noise"):
        driver.weights_of(NoisyRetrieval(base, 2e-2), data, context)
    other = FakeRetrieval(base.cases, base.labels, tau=2.5)  # a different model with the same state digest
    with pytest.raises(AssertionError, match="beyond float noise"):
        driver.weights_of(other, data, context)


# ----------------------------------------------------------------------------- driver end to end


@pytest.mark.parametrize("mode", adapter.MODES)
def test_driver_records_units_and_summarizes(tmp_path, monkeypatch, mode):
    from tools import t1_allcase_pair_rf as pairrf
    from tools import t1_pair_gate as driver
    from model.t1.pairwise_adaptation import metrics
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    model, data = fake("regression")
    reference = adapter.build_context(model, data, 10)
    row = {f"{s}_rmse_pre": metrics(reference[s]["p0_all"], reference[s]["target"], "regression")["error"]
           for s in ("val", "test")}
    ids = dict(source=dict(unit="t1/src/core", identity="x"), parity=dict(unit="t1/src/ro", identity="y"))
    monkeypatch.setattr(pairrf, "source_ids", lambda *a: ids)
    monkeypatch.setattr(pairrf, "source_for", lambda *a: dict(ids=ids, parity_unit="t1/src/ro", parity_row=row,
                                                              controls={}, load=lambda: (model, data)))
    monkeypatch.setattr(pairrf, "dataset_key", lambda task: "fake")
    small = dict(n_estimators=8, tree_step=4, max_depth=4, max_features=.7, forest_kind="random_forest", bootstrap=True)
    grids = dict(pairrf.heuzi())
    grids["pair"] = {"l0": dict(small, min_samples_leaf=2), "l1": dict(small, min_samples_leaf=5)}
    monkeypatch.setattr(pairrf, "heuzi", lambda: grids)
    other = adapter.MODES[1 - adapter.MODES.index(mode)]  # force the ungated tool to choose ``mode``
    monkeypatch.setattr(adapter, "selection_key", lambda row: (row["mode"] == other, row["val_error"], row["candidate"]))
    pairrf.run_split("pg_src", "regression__fake", 50, arms=("core",), K=10, families=("pair",))
    W_calls = []
    monkeypatch.setattr(driver, "retrieval_matrix", lambda task, seed, arm, root, context: W_calls.append(1)
                        or driver.weights_of(model, data, context))
    driver.run_split("pg_t", "regression__fake", 50, ("core",), pairrf_study="pg_src", epochs=3)
    gate = tracking.load_unit(driver.ukey("pg_t", "regression__fake", "core_gate", 50), config=None, arrays=False)
    from model.t1 import records
    rows = records.record(gate, "rows")
    assert {r["variant"] for r in rows} == {pg.RETRIEVAL, *pg.VARIANTS}
    eval_row = records.record(tracking.load_unit(pairrf.ukey("pg_src", "regression__fake", "core_eval", 50),
                                                 config=None, arrays=False), "row")
    ungated = next(r for r in rows if r["variant"] == "ungated")
    assert ungated["test_error"] == pytest.approx(eval_row["test_error"], abs=1e-12)  # the recorded ungated forest
    assert ungated["mode"] == eval_row["selected_mode"] == mode
    by = {r["variant"]: r for r in rows}
    assert by[pg.RETRIEVAL]["test_error"] == pytest.approx(eval_row["test_retrieval_error"], abs=1e-12)
    closed_ref = eval_row["test_retrieval_error"] if mode == "res" else eval_row["test_ren_base_error"]
    assert by["closed"]["test_error"] == pytest.approx(closed_ref, abs=1e-9)
    for k in range(pg.N_FOLDS):
        cf = tracking.load_unit(driver.ukey("pg_t", "regression__fake", f"core_cf{k}", 50), config=None, arrays=False)
        assert "model" in cf.states()
    # a second run reuses every unit
    monkeypatch.setattr(driver, "fit_forest", lambda *a, **k: (_ for _ in ()).throw(AssertionError("refit")))
    monkeypatch.setattr(pg, "train_gate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrained")))
    driver.run_split("pg_t", "regression__fake", 50, ("core",), pairrf_study="pg_src", epochs=3)
    out = tmp_path / "summary"
    driver.summarize("pg_t", ["regression__fake"], [50], ("core",), out_dir=out)
    got = list(csv.DictReader(open(out / "pairgate_rows.csv")))
    assert len(got) == len(pg.VARIANTS) + 1
    text = (out / "pairgate_summary.md").read_text()
    assert "exploratory, our choice, not a PI decision" in text and "loss-oracle headroom" in text
    assert "vs_retrieval" in text and "vs_closed" not in text and "mode base" in text
