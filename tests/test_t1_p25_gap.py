"""Tests of the P25 diagnostic (model/t1/nnknn_p25.py, tools/t1_p25_gap.py; study p25_gap_20261215_r760).

Exploratory, our choice, not a PI decision. Loose numerical tolerances only (no bitwise checks)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from model.common import tracking  # noqa: E402
from model.t1 import nnknn_p25 as p25  # noqa: E402
from tools import t1_p25_gap as gap  # noqa: E402

RTOL, ATOL = 1e-4, 1e-5


# ----------------------------------------------------------------------------- the notebook's network, ported
# From upstream nnknn.ipynb at fd957e9 (cells GlocalFeatureWeight, find_default_bias_knn, scaled_sigmoid,
# CaseNetsClassifier.forward), with the notebook's globals passed in: no feature extractor, no case sampling,
# neg_weight_flag False, explanation off.


class NBGlocalFeatureWeight(nn.Module):
    def __init__(self, feature_dim, set_num):
        super().__init__()
        self.feature_dim = feature_dim
        self.feature_weights = nn.Parameter(torch.rand((set_num, feature_dim)), requires_grad=True)
        if set_num == 1:
            self.feature_weights = nn.Parameter(torch.ones((set_num, feature_dim)), requires_grad=True)

    def forward(self, case_distance, glocal_weights):
        pos_feature_weights = F.leaky_relu(self.feature_weights, negative_slope=0.001)
        glocal_weights = F.leaky_relu(glocal_weights, negative_slope=0.001)
        weight_factors = torch.matmul(glocal_weights, pos_feature_weights)
        return case_distance * weight_factors.unsqueeze(0)


def nb_find_default_bias_knn(X, k=5, num_samples=5000, batch_size=64):
    num_cases = X.shape[0]
    all_kth = []
    X_flat = X.view(X.shape[0], -1)
    sampled_indices = torch.randperm(num_cases)[:num_samples]
    sampled_cases = X_flat[sampled_indices]
    for i in range(0, num_cases, batch_size):
        batch = X_flat[i:i + batch_size]
        distances = torch.cdist(batch, sampled_cases)
        batch_indices = torch.arange(i, min(i + batch_size, num_cases))
        mask = (batch_indices.unsqueeze(1) == sampled_indices.unsqueeze(0))
        distances[mask] = float('inf')
        k_actual = min(k, num_samples)
        all_kth.extend(torch.topk(distances, k=k_actual, largest=False).values[:, -1].tolist())
    return sum(all_kth) / len(all_kth)


class NBCaseNetsClassifier(nn.Module):
    def __init__(self, cases, labels, glocal_weightor, case_default_bias, glocal_fw_set_num):
        super().__init__()
        self.cases, self.labels, self.glocal_weightor = cases, labels, glocal_weightor
        self.case_default_bias = case_default_bias
        self.biases = nn.Parameter(torch.full((len(cases),), case_default_bias))
        self.weights = nn.Parameter(torch.ones(len(cases)))
        self.negative_weights = nn.Parameter(torch.ones(len(cases)))
        self.glocal_weights = nn.Parameter(torch.softmax(torch.ones(len(cases), glocal_fw_set_num), dim=-1))

    def scaled_sigmoid(self, x):
        A = self.case_default_bias
        return torch.sigmoid((8 / A) * x + (0 - 4))

    def forward(self, query):
        batch_size = query.size(0)
        case_indices = torch.arange(len(self.cases))
        case_features = self.cases[case_indices]
        q = query.unsqueeze(1).expand(-1, len(case_indices), -1)
        c = case_features.unsqueeze(0).expand(batch_size, -1, -1)
        el = (q - c) ** 2
        el = self.glocal_weightor(el, self.glocal_weights[case_indices])
        distances = torch.sqrt(torch.relu(torch.sum(el, dim=-1)))
        pre = self.scaled_sigmoid(self.biases[case_indices] - distances)
        act = pre * self.weights[case_indices]
        weighted = act.unsqueeze(2) * self.labels[case_indices].unsqueeze(0)
        return weighted.sum(dim=1)


def tiny_zebra(n_per=6, seed=3):
    rng = np.random.default_rng(seed)
    x = np.repeat(np.linspace(0, 100, 6), n_per // 3)
    y = rng.random(len(x)) * 100
    X = np.column_stack((x, y)).astype(np.float32)
    lab = (x % 20 != 0).astype(np.int64)
    return torch.tensor(X), torch.tensor(lab)


@pytest.mark.parametrize("S,k", [(1, 1), (1, 5), (4, 1), (4, 5)])
def test_p25_end_equals_the_notebook_network(S, k):
    X, y = tiny_zebra()
    seed = 7
    ours = p25.P25Net(X, y, 2, p25.P25_END, S=S, k=k, seed=seed)
    # initialisation: notebook bias rule on the same case base, F (rand, ones when S = 1) from the same seed, G = 1/S
    B = nb_find_default_bias_knn(X, k=k)
    assert ours.bias_init_value == pytest.approx(B, rel=1e-5)
    torch.manual_seed(seed)
    gw = NBGlocalFeatureWeight(2, S)
    nb = NBCaseNetsClassifier(X, F.one_hot(y, 2).float(), gw, B, S)
    torch.testing.assert_close(ours.feature_weights.detach(), gw.feature_weights.detach())
    torch.testing.assert_close(ours.glocal_weights.detach(), nb.glocal_weights.detach())
    torch.testing.assert_close(ours.biases.detach(), nb.biases.detach())
    torch.testing.assert_close(ours.case_weights.detach(), nb.weights.detach())
    assert float(ours.slope_ref) == pytest.approx(B, rel=1e-6)
    # perturbed parameters, copied to both: forward and CrossEntropyLoss on the class sums agree
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for mine, theirs in ((ours.biases, nb.biases), (ours.case_weights, nb.weights),
                             (ours.glocal_weights, nb.glocal_weights), (ours.feature_weights, gw.feature_weights)):
            v = theirs + 0.3 * torch.randn(theirs.shape, generator=g) * theirs.abs().mean().clamp_min(0.1)
            theirs.copy_(v)
            mine.copy_(v)
    queries = torch.cat([X[:4], X[:3] + 3.0])  # training rows (no leave-one-out in P25) and new points
    targets = torch.cat([y[:4], y[:3]])
    s_ours, s_nb = ours(queries), nb(queries)
    torch.testing.assert_close(s_ours, s_nb, rtol=RTOL, atol=ATOL)
    parts = ours.forward_parts(queries, query_ids=torch.arange(len(queries)) % len(X))
    torch.testing.assert_close(parts["sums"], s_nb, rtol=RTOL, atol=ATOL)  # loo off: ids change nothing
    l_ours, l_nb = ours.loss(s_ours, targets), nn.CrossEntropyLoss()(s_nb, targets)
    assert float(l_ours.detach()) == pytest.approx(float(l_nb.detach()), rel=1e-5)
    # one optimiser step each (notebook: Adam, three groups at one lr, weight decay 1e-5, clipping 0.5)
    lr = 5e-2
    opt_o = p25.make_optimizer(ours, lr)
    case_params = [p for p in nb.parameters() if id(p) not in {id(gw.feature_weights)}]
    opt_n = torch.optim.Adam([{"params": [], "lr": lr}, {"params": [gw.feature_weights], "lr": lr},
                              {"params": case_params, "lr": lr}], weight_decay=1e-5)
    for model, opt, loss in ((ours, opt_o, l_ours), (nb, opt_n, l_nb)):
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        opt.step()
    for mine, theirs in ((ours.biases, nb.biases), (ours.case_weights, nb.weights),
                         (ours.glocal_weights, nb.glocal_weights), (ours.feature_weights, gw.feature_weights)):
        torch.testing.assert_close(mine.detach(), theirs.detach(), rtol=RTOL, atol=ATOL)


# ----------------------------------------------------------------------------- the ac end


def _ac_data(seed=0, n=48, d=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + 16, d)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0).astype(np.int64)
    return (torch.tensor(X[:n]), torch.tensor(y[:n]), torch.tensor(X[n:]), torch.tensor(y[n:]))


@pytest.mark.parametrize("S,tau", [(1, 1.0), (4, 0.5)])
def test_ac_end_behaves_like_allcase_fix(S, tau):
    from model.common.core import CoreConfig
    from model.t1 import allcase_fix as af
    X, y, Xv, yv = _ac_data()
    seed, lr, epochs = 5, 1e-2, 12
    cc = CoreConfig(task_type="classification", seed=seed, epochs=epochs, patience=100, pre_topk_mask=False,
                    representation="raw", top_k=10, lr_case=lr, glocal_fw_set_num=S, tau=tau, batch_size=16,
                    lr_glocal=lr, lr_feature=lr * 0.1)
    ref = af.build(X, y, cc, 2, af.SWITCHES["nnknn_ac"])
    ours = p25.P25Net(X, y, 2, p25.AC_END, S=S, tau=tau, seed=seed)
    assert ours.bias_init_value == pytest.approx(ref.base.case_default_bias, rel=1e-5)
    torch.testing.assert_close(ours.feature_weights.detach(), ref.base.glocal_weightor.feature_weights.detach())
    p_ref = af.predict_tensor(ref, Xv)
    s = ours(Xv)
    torch.testing.assert_close(s / s.sum(1, keepdim=True), p_ref, rtol=RTOL, atol=ATOL)
    # training queries: leave-one-out by id and the floored class-mass NLL, as AllCaseFix
    r = ref.retrieve(X[:6], query_case_ids=torch.arange(6))
    loss_ref, _ = ref.task_loss(r, y[:6])
    parts = ours.forward_parts(X[:6], query_ids=torch.arange(6))
    assert float(ours.loss(parts["sums"], y[:6]).detach()) == pytest.approx(float(loss_ref.detach()), rel=1e-5)
    # a few epochs of training with the same seed: same best epoch, close validation predictions
    _, rec = af.train(ref, X, y, Xv, yv, cc)
    out = p25.train(ours, X, y, lr=lr, batch_size=16, epochs=epochs, patience=100, seed=seed,
                    streams={"val": (Xv, yv)}, rules=("val_loss",))
    assert out["rules"]["val_loss"]["epoch"] == rec["best_epoch"]
    assert out["rules"]["val_loss"]["value"] == pytest.approx(rec["best_val"], rel=1e-3, abs=1e-4)
    p25.load_state(ours, out["rules"]["val_loss"]["state"])
    s = ours(Xv)
    torch.testing.assert_close(s / s.sum(1, keepdim=True), af.predict_tensor(ref, Xv), rtol=1e-3, atol=1e-3)


# ----------------------------------------------------------------------------- each switch changes only its part


def _pair(switch, base=None, **kw):
    X, y = tiny_zebra()
    base = dict(p25.P25_END if base is None else base)
    a = p25.P25Net(X, y, 2, base, seed=3, **kw)
    b = p25.P25Net(X, y, 2, {**base, switch: [v for v in p25.SWITCHES[switch] if v != base[switch]][0]}, seed=3, **kw)
    return X, y, a, b


def test_act_switch_changes_only_the_gate():
    X, y, a, b = _pair("act", S=4, k=5, tau=1.0)
    pa, pb = a.forward_parts(X[:5] + 1), b.forward_parts(X[:5] + 1)
    torch.testing.assert_close(pa["distances"], pb["distances"])
    torch.testing.assert_close(pa["scores"], pb["scores"])
    assert not torch.allclose(pa["activations"], pb["activations"])
    torch.testing.assert_close(pb["activations"].sum(1), torch.ones(5))  # softmax: normalised over cases
    assert not torch.allclose(pa["activations"].sum(1), torch.ones(5))  # sigmoid: per case, no normalisation


def test_case_weight_switch_adds_only_the_case_weight():
    X, y, a, b = _pair("case_weight", S=4, k=5)
    names_a = {n for n, _ in a.named_parameters()}
    names_b = {n for n, _ in b.named_parameters()}
    assert names_a - names_b == {"case_weights"} and not names_b - names_a
    torch.testing.assert_close(a(X), b(X))  # case weights start at 1
    with torch.no_grad():
        a.case_weights.fill_(2.0)
    torch.testing.assert_close(a(X), 2 * b(X))


def test_loss_switch_changes_only_the_loss():
    X, y, a, b = _pair("loss", S=1, k=5)
    torch.testing.assert_close(a(X), b(X))
    s = a(X)
    assert float(a.loss(s, y)) == pytest.approx(float(F.cross_entropy(s, y)))
    p = s / s.sum(1, keepdim=True)
    expected = F.nll_loss(((p.clamp_min(0) + 1e-8) / (p.clamp_min(0) + 1e-8).sum(1, keepdim=True)).log(), y)
    assert float(b.loss(s, y)) == pytest.approx(float(expected), rel=1e-6)


@pytest.mark.parametrize("act", ["sigmoid", "softmax"])
def test_loo_switch_excludes_only_the_own_case_in_training(act):
    X, y, a, b = _pair("loo", base={**p25.P25_END, "act": act}, S=1, k=5)
    torch.testing.assert_close(a(X), b(X))  # queries without ids: identical
    ids = torch.arange(len(X))
    pa, pb = a.forward_parts(X, query_ids=ids), b.forward_parts(X, query_ids=ids)
    assert float(pa["activations"].diagonal().min()) > 0  # off: the own case is seen
    assert float(pb["activations"].diagonal().abs().max()) == 0.0  # on: excluded
    off = ~torch.eye(len(X), dtype=torch.bool)
    if act == "sigmoid":
        torch.testing.assert_close(pa["activations"][off], pb["activations"][off])


def test_scale_switch_is_the_training_fitted_standard_scaler():
    X = np.random.default_rng(0).normal(5, 3, size=(30, 2)).astype(np.float32)
    case = np.arange(20)
    np.testing.assert_array_equal(gap.scaled(X, case, "raw"), X)
    Z = gap.scaled(X, case, "standard")
    np.testing.assert_allclose(Z[case].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(Z[case].std(0), 1, atol=1e-4)
    assert not np.allclose(Z[20:].mean(0), 0, atol=1e-3)  # fitted on the case base only


def test_bias_switch_changes_only_the_bias_and_slope():
    X, y, a, b = _pair("bias_init", S=4, k=1)
    torch.testing.assert_close(a.feature_weights, b.feature_weights)
    torch.testing.assert_close(a.glocal_weights, b.glocal_weights)
    assert a.bias_init_value != pytest.approx(b.bias_init_value)
    assert b.bias_init_value == pytest.approx(p25.ac_bias(X, b.weights().detach()), rel=1e-6)
    # S = 1 (W = 1) and k = 5: the two rules give the same value (unweighted = learned at init)
    _, _, c, d = _pair("bias_init", S=1, k=5)
    assert c.bias_init_value == pytest.approx(d.bias_init_value, rel=1e-5)


def test_softmax_is_invariant_to_the_bias_level():
    X, y = tiny_zebra()
    a = p25.P25Net(X, y, 2, p25.AC_END, S=1, tau=0.5, seed=1)
    s = a(X + 1)
    with torch.no_grad():
        a.biases.add_(3.0)
    torch.testing.assert_close(a(X + 1), s)


# ----------------------------------------------------------------------------- data


def test_paper_data_is_the_legacy_generator_output():
    import datasets.cls_small_data as legacy
    for task, fn in (("zebra", "Zebra"), ("zebra_special", "Zebra_Special"), ("iris", "Iris"), ("wine", "Wine"),
                     ("breast_cancer", "Breast_Cancer"), ("digits", "Digits")):
        state = np.random.get_state()
        X, y = gap.paper_dataset(task)
        after = np.random.get_state()
        assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(state, after))
        LX, Ly = getattr(legacy, fn)()
        np.testing.assert_array_equal(X, LX.numpy())
        np.testing.assert_array_equal(y, Ly.numpy())
    X, y = gap.paper_dataset("zebra")
    assert X.shape == (110, 2) and X.max() > 90  # raw coordinates
    from datasets.classification_data import _balance_scale
    BX, By = _balance_scale()
    X, y = gap.paper_dataset("balance")
    np.testing.assert_array_equal(X, BX.numpy())
    np.testing.assert_array_equal(y, By.numpy())


def test_paper_folds_and_split_variant():
    from sklearn.model_selection import KFold
    sd = gap.paper_split("zebra_special", 3)
    ref = list(KFold(n_splits=10, shuffle=True, random_state=42).split(np.arange(220)))[3]
    tr, none, te = sd["variants"]["full"]
    assert none is None
    np.testing.assert_array_equal(tr, ref[0])
    np.testing.assert_array_equal(te, ref[1])
    case, val, te2 = sd["variants"]["split"]
    np.testing.assert_array_equal(te2, te)
    assert len(val) == len(te) and not set(case) & set(val)
    assert sorted(set(case) | set(val)) == sorted(tr)


def test_t1_split_uses_the_t1_indices_and_scaler():
    from model.t1 import data as t1data
    sd = gap.t1_split("zebra", 51)
    d = t1data.make_splits("zebra", "classification", 51, test_frac=0.2, val_frac=0.2)
    case, val, test = sd["variants"]["split"]
    Z = gap.scaled(sd["X"], case, "standard")
    np.testing.assert_allclose(Z[case], d.X_train.numpy(), atol=1e-5)
    np.testing.assert_allclose(Z[test], d.X_test.numpy(), atol=1e-5)
    np.testing.assert_array_equal(sd["y"][val], d.y_val.numpy())


@pytest.mark.parametrize("protocol,split", [("paper", 0), ("t1", 50)])
def test_zebra_special_groups_follow_the_generator_block(protocol, split):
    """The first generator block (x on the grid 0..100, x decides the class) includes rows at exactly x = 100; the
    groups follow the row origin, not a raw-x threshold."""
    sd = gap.split_data(protocol, "zebra_special", split)
    X = sd["X"]
    assert len(X) == 220
    first = np.arange(220) < 110
    assert np.all(X[first, 0] <= 100) and np.all(X[~first, 0] >= 100)
    at100 = first & (X[:, 0] == 100)
    assert at100.sum() == 10  # one grid value of the first block, ten rows
    case = sd["variants"]["full" if protocol == "paper" else "split"][0]
    g = gap.case_groups("zebra_special", len(X), case)
    np.testing.assert_array_equal(g["x_relevant"], first[case])
    np.testing.assert_array_equal(g["y_relevant"], ~first[case])
    assert g["x_relevant"][at100[case]].all() and at100[case].any()
    assert set(gap.case_groups("zebra", 110, np.arange(5))) == {"all"}


# ----------------------------------------------------------------------------- selection rules


def test_selection_rules_on_a_synthetic_curve():
    acc = [0.5, 0.7, 0.7, 0.9, 0.8, 0.85, 0.9, 0.88, 1.0]
    r = p25.select_on_curve(acc, "max", patience=3)  # strict improvement: the first 0.9 (epoch 4), stops at 8
    assert (r["epoch"], r["value"], r["stop_epoch"]) == (4, 0.9, 8)
    r = p25.select_on_curve(acc, "max", patience=10)
    assert (r["epoch"], r["value"], r["stop_epoch"]) == (9, 1.0, None)
    loss = [1.0, 0.8, 0.8 - 1e-12, 0.79, 0.85, 0.7]
    r = p25.select_on_curve(loss, "min", patience=1)  # 1e-12 is no improvement (tolerance 1e-9); one bad epoch is allowed
    assert (r["epoch"], r["value"]) == (6, 0.7) and r["stop_epoch"] is None
    r = p25.select_on_curve(loss[:5], "min", patience=1)
    assert (r["epoch"], r["value"]) == (4, 0.79) and r["stop_epoch"] is None
    r = p25.select_on_curve(loss, "min", patience=0)
    assert (r["epoch"], r["stop_epoch"]) == (2, 3)


def test_training_trackers_equal_the_rules_applied_to_the_curve():
    X, y = tiny_zebra()
    model = p25.P25Net(X, y, 2, p25.P25_END, S=4, k=1, seed=0)
    out = p25.train(model, X, y, lr=5e-2, batch_size=8, epochs=60, patience=4, seed=0,
                    streams={"val": (X[:6] + 2, y[:6]), "test": (X[6:] + 1, y[6:])},
                    rules=tuple(p25.RULES))
    h = out["history"]
    for name, (stream, metric, mode, fixed) in p25.RULES.items():
        pat = 4 if fixed is None else fixed
        assert p25.rule_patience(name, 4) == pat
        ref = p25.select_on_curve([row[f"{stream}_{metric}"] for row in h], mode, pat)
        assert out["rules"][name]["epoch"] == ref["epoch"]
        if ref["stop_epoch"] is not None:
            assert out["rules"][name]["stopped"]
    # training stops when every rule has stopped (or at the budget): the patience-100 rules keep it going
    assert out["epochs_run"] == 60 or all(r["stopped"] for r in out["rules"].values())
    assert not out["rules"]["test_acc_p100"]["stopped"] and out["epochs_run"] == 60
    # the patience-100 rule on the curve equals a separate run stopped by patience 100 alone
    model2 = p25.P25Net(X, y, 2, p25.P25_END, S=4, k=1, seed=0)
    alone = p25.train(model2, X, y, lr=5e-2, batch_size=8, epochs=60, patience=100, seed=0,
                      streams={"test": (X[6:] + 1, y[6:])}, rules=("test_acc",))
    assert alone["rules"]["test_acc"]["epoch"] == out["rules"]["test_acc_p100"]["epoch"]


# ----------------------------------------------------------------------------- arms, units, jobs, summary


def test_arm_ladder_and_grids():
    assert set(gap.LADDER) == {"p25", "ac_like", *gap.FLIP_FROM_P25.values(), *gap.FLIP_FROM_AC.values()}
    assert set(gap.ARMS) == set(gap.LADDER) | set(gap.LOWTAU_ARMS) | set(gap.HLR_ARMS)
    for arm in gap.LADDER:
        origin, spec = gap.ARMS[arm]
        start = p25.P25_END if origin == "p25" else p25.AC_END
        diff = {k for k in spec if spec[k] != start[k]}
        assert len(diff) == (0 if arm in ("p25", "ac_like") else 1)
    assert len(gap.arm_grid("p25")) == 16 and len(gap.arm_grid("ac_like")) == 16
    assert len(gap.arm_grid("p25_softmax")) == 32 and len(gap.arm_grid("ac_sigmoid")) == 4
    assert sum(len(gap.arm_grid(a)) for a in gap.LADDER) == 220
    # batch 100 (config) and 32 (the authors' recorded run) on the P25 side, ac's 64 on the ac side
    for arm, (origin, _) in gap.ARMS.items():
        assert {p["batch"] for p in gap.arm_grid(arm)} == ({100, 32} if origin == "p25" else {64})
    assert gap.arm_grid("p25")[0]["batch"] == 100
    assert len({gap.cid(p) for a in gap.ARMS for p in gap.arm_grid(a)}) > 1


def test_arms_json_matches_the_tool():
    assert gap.main(["arms", "--check"]) == 0


def test_job_lines():
    lines = gap.job_lines("p25_gap_20261215_r760", "first")
    assert len(lines) == 2 * 2 * 2 + 1 and lines[-1].endswith("summarize --study p25_gap_20261215_r760")
    assert not any(a in line for line in lines for a in gap.LOWTAU_ARMS)  # the first batch as it ran
    second = gap.job_lines("p25_gap_20261215_r760", "second")
    assert sum("--tasks digits" in line for line in second) == 2 * (len(gap.LADDER) + len(gap.LOWTAU_ARMS))
    assert not any(a in line for line in second for a in gap.HLR_ARMS)  # the second batch as it was queued
    lowtau_group = "--arm " + " ".join(gap.LOWTAU_ARMS)
    for task in ("iris", "wine"):  # cheap: one more grouped line per protocol
        assert sum(f"--tasks {task} " in line and line.endswith(lowtau_group) for line in second) == 2
    for task in ("breast_cancer", "balance", "digits"):
        for arm in gap.LOWTAU_ARMS:
            assert sum(f"--tasks {task} " in line and line.endswith(f"--arm {arm}") for line in second) == 2
    lowtau = gap.job_lines("p25_gap_20261215_r760", "lowtau")
    assert len(lowtau) == 2 * 2 + 1 and all(line.endswith(lowtau_group) for line in lowtau[:-1])
    assert {line.split("--tasks ")[1].split()[0] for line in lowtau[:-1]} == {"zebra", "zebra_special"}
    hlr = gap.job_lines("p25_gap_20261215_r760", "hlr")
    assert len(hlr) == 2 * 2 + 1 and all(line.endswith("--arm ac_lowtau_hlr") for line in hlr[:-1])
    assert {(line.split("--tasks ")[1].split()[0], line.split("--protocol ")[1].split()[0]) for line in hlr[:-1]} == {
        (t, p) for t in ("zebra", "zebra_special") for p in ("paper", "t1")}
    everything = gap.job_lines("p25_gap_20261215_r760", "all")
    assert everything == lines[:-1] + lowtau[:-1] + second[:-1] + hlr


# ----------------------------------------------------------------------------- lowtau arms (added 2026-12-15)

# fingerprints of the 14 ladder arms as committed in 3e02ead (before the lowtau arms): their arms.json entries, and
# every unit key and unit config (both protocols, one split, a fixed data digest)
LADDER_ARMS_SHA = "7f8e779dd13b34b8a8d83c80ca5882403bb38bf261ad4797b7855f53ec74c532"
LADDER_UNITS_SHA = "054931db405bd62c1a0886ff340e64794ffe91df8aa302ad28a19d58275b6573"
LADDER_ORDER = ("p25", "p25_softmax", "p25_nocw", "p25_massnll", "p25_loo", "p25_standard", "p25_acbias",
                "ac_like", "ac_sigmoid", "ac_cw", "ac_cesums", "ac_noloo", "ac_raw", "ac_knnbias")


def test_ladder_arms_unchanged_against_the_committed_arms_json():
    import hashlib
    assert set(gap.LADDER) == set(LADDER_ORDER)
    doc = json.loads((gap.PACK / "arms.json").read_text())
    entries = {a: doc["arms"][a] for a in LADDER_ORDER}
    assert hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest() == LADDER_ARMS_SHA
    # the ladder entries come first, in their original order; the lowtau arms are appended
    assert list(doc["arms"]) == list(gap.LADDER) + list(gap.LOWTAU_ARMS) + list(gap.HLR_ARMS)
    h = hashlib.sha256()
    for arm in LADDER_ORDER:
        for params in gap.arm_grid(arm):
            for protocol, split in (("paper", 3), ("t1", 51)):
                k = gap.unit_key("S", protocol, "zebra", arm, gap.cid(params), split)
                c = gap.unit_config("S", protocol, "zebra", arm, params, split, "d" * 64, gap.EPOCHS[protocol],
                                    gap.PATIENCE)
                h.update(json.dumps([k.run_id, str(k), c], sort_keys=True, default=str).encode())
    assert h.hexdigest() == LADDER_UNITS_SHA


def test_lowtau_arms_and_grids():
    assert gap.LOWTAU_TAU == (0.005, 0.01, 0.02, 0.05, 0.1)
    assert gap.ARMS["ac_lowtau"] == ("ac", p25.AC_END)
    assert gap.ARMS["ac_lowtau_ce"] == ("ac", {**p25.AC_END, "loss": "ce_sums"})
    assert gap.ARMS["ac_raw_ce"] == ("ac", {**p25.AC_END, "loss": "ce_sums", "scale": "raw"})
    like = gap.arm_grid("ac_like")
    for arm in ("ac_lowtau", "ac_lowtau_ce"):
        g = gap.arm_grid(arm)
        assert len(g) == 2 * 5 * 2
        assert {p["tau"] for p in g} == set(gap.LOWTAU_TAU)
        assert {(p["S"], p["lr"], p["batch"], p["k"]) for p in g} == {(p["S"], p["lr"], p["batch"], p["k"]) for p in like}
        assert not {gap.cid(p) for p in g} & {gap.cid(p) for p in like}
    assert gap.arm_grid("ac_raw_ce") == like
    for arm in gap.LOWTAU_ARMS:
        assert gap.active_hparams(arm) == ("S", "lr", "batch", "tau")
        # the lowest tau with raw-scale distances: forward pass and loss stay finite
        X, y = torch.rand(12, 2) * 100, torch.arange(12) % 2
        net = p25.P25Net(X, y, 2, gap.ARMS[arm][1], S=1, k=5, tau=min(gap.LOWTAU_TAU), seed=0)
        sums = net(X[:4])
        assert torch.isfinite(sums).all() and torch.isfinite(net.loss(sums, y[:4]))


def test_lowtau_summary_section_on_synthetic_units(tmp_path, monkeypatch):
    _runs(tmp_path, monkeypatch)
    study = "p25lowtau"
    units = [  # (arm, params, test accuracy on f0, f1), paper protocol, zebra, full variant only
        ("ac_like", _cfg("ac_like", S=1, lr=1e-2, tau=0.25), 0.6, 0.7),
        ("ac_raw", _cfg("ac_raw", S=1, lr=1e-2, tau=0.5), 0.8, 0.8),
        ("ac_cesums", _cfg("ac_cesums", S=1, lr=1e-2, tau=0.25), 0.5, 0.5),
        ("p25", _cfg("p25", S=4, k=5, lr=1e-2, batch=100), 1.0, 1.0),
        ("ac_lowtau", _cfg("ac_lowtau", S=1, lr=1e-2, tau=0.01), 0.9, 1.0),
        ("ac_lowtau", _cfg("ac_lowtau", S=1, lr=1e-2, tau=0.1), 0.7, 0.7),
        ("ac_lowtau", _cfg("ac_lowtau", S=4, lr=1e-2, tau=0.1), 0.8, 0.7),
        ("ac_lowtau_ce", _cfg("ac_lowtau_ce", S=1, lr=1e-3, tau=0.005), 1.0, 1.0),
    ]
    for arm, params, a0, a1 in units:
        for split, acc in ((0, a0), (1, a1)):
            variants = {"full": dict(rules={"test_acc": _rule(acc), "test_acc_p100": _rule(acc)}, epochs_run=9)}
            _write_fake_unit(study, "paper", "zebra", arm, params, split, variants)
    out, missing = gap.summarize(study, tmp_path / "out")
    assert missing > 0
    import csv
    text = (out / "summary.md").read_text()
    assert "## 8. Low temperature and the paper's loss from the ac end" in text and "8b. Tau profile" in text
    rows = [r for r in csv.DictReader((out / "lowtau.csv").open()) if r["reading"] == "paper_i"]
    got = {(r["arm"], r["reference"]): r for r in rows}
    assert {a for a, _ in got} == {"ac_lowtau", "ac_lowtau_ce"}  # ac_raw_ce has no unit
    r = got[("ac_lowtau", "ac_like")]
    assert r["arm_tau"] == "0.01" and r["reference_tau"] == "0.25"
    assert float(r["arm_mean"]) == pytest.approx(0.95) and float(r["diff_mean"]) == pytest.approx(0.95 - 0.65)
    assert (int(r["diff_up"]), int(r["diff_tie"]), int(r["diff_down"])) == (2, 0, 0)
    r = got[("ac_lowtau", "ac_raw")]
    assert r["reference_tau"] == "0.5" and float(r["diff_mean"]) == pytest.approx(0.15)
    r = got[("ac_lowtau", "p25")]
    assert r["reference_tau"] == "-" and float(r["diff_mean"]) == pytest.approx(-0.05)
    assert (int(r["diff_up"]), int(r["diff_tie"]), int(r["diff_down"])) == (0, 1, 1)
    r = got[("ac_lowtau_ce", "ac_cesums")]
    assert r["arm_tau"] == "0.005" and float(r["diff_mean"]) == pytest.approx(0.5)
    prof = {(r["arm"], float(r["tau"])): r for r in csv.DictReader((out / "lowtau_tau_profile.csv").open())
            if r["reading"] == "paper_i"}
    # tau 0.1: S4 (0.75) beats S1 (0.70); tau 0.01: the only configuration
    assert float(prof[("ac_lowtau", 0.1)]["mean"]) == pytest.approx(0.75)
    assert prof[("ac_lowtau", 0.1)]["cid"] == gap.cid(_cfg("ac_lowtau", S=4, lr=1e-2, tau=0.1))
    assert float(prof[("ac_lowtau", 0.01)]["mean"]) == pytest.approx(0.95)
    assert float(prof[("ac_like", 0.25)]["mean"]) == pytest.approx(0.65)
    comp = list(csv.DictReader((out / "completeness.csv").open()))
    assert {r["batch"] for r in comp if r["arm"] in gap.LOWTAU_ARMS} == {"lowtau"}
    assert {r["batch"] for r in comp if r["arm"] in gap.LADDER} == {"ladder"}
    assert "| ac_lowtau_hlr |" not in text   # no hlr unit: section 1 has no hlr row (layout as before)


def _runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    return root


def _fake_split(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack((np.repeat(np.linspace(0, 100, 10), n // 10), rng.random(n) * 100)).astype(np.float32)
    y = (X[:, 0] % 20 != 0).astype(np.int64)
    idx = rng.permutation(n)
    return dict(X=X, y=y, variants={"full": (np.sort(idx[:36]), None, np.sort(idx[36:])),
                                    "split": (np.sort(idx[:32]), np.sort(idx[32:36]), np.sort(idx[36:]))},
                source="synthetic test data")


def test_units_are_recorded_and_never_retrained(tmp_path, monkeypatch):
    _runs(tmp_path, monkeypatch)
    sd = _fake_split()
    params = gap.arm_grid("p25")[0]
    rid, trained = gap.run_unit("p25test", "paper", "zebra_special", "p25", params, 0, epochs=6, patience=2, sd=sd)
    assert trained
    rid2, trained2 = gap.run_unit("p25test", "paper", "zebra_special", "p25", params, 0, epochs=6, patience=2, sd=sd)
    assert rid2 == rid and not trained2
    with pytest.raises(tracking.ConfigMismatchError):
        gap.run_unit("p25test", "paper", "zebra_special", "p25", params, 0, epochs=7, patience=2, sd=sd)
    rows = gap.collect("p25test")
    assert len(rows) == 1 and set(rows[0]["variants"]) == {"full", "split"}
    assert set(rows[0]["variants"]["split"]["rules"]) == {"test_acc", "test_acc_p100", "val_acc", "val_acc_p100",
                                                          "val_loss"}
    assert set(rows[0]["variants"]["full"]["rules"]) == {"test_acc", "test_acc_p100"}
    pats = rows[0]["variants"]["full"]["rules"]["test_acc"]["patterns"]
    assert set(pats["groups"]) == {"x_relevant", "y_relevant"}
    unit = tracking.load_run(tracking.unit_dir(gap.unit_key("p25test", "paper", "zebra_special", "p25",
                                                            gap.cid(params), 0)), arrays=False)
    assert {"full__test_acc", "full__test_acc_p100", "split__val_acc", "split__val_acc_p100", "split__val_loss",
            "split__test_acc", "split__test_acc_p100"} <= set(unit.states())
    state = unit.load_state("split__val_acc")
    model = p25.P25Net(torch.tensor(gap.scaled(sd["X"], sd["variants"]["split"][0], "raw")[sd["variants"]["split"][0]]),
                       torch.tensor(sd["y"][sd["variants"]["split"][0]]), 2, p25.P25_END, S=params["S"], k=params["k"])
    p25.load_state(model, state)
    te = sd["variants"]["split"][2]
    acc = p25.evaluate(model, torch.tensor(sd["X"][te]), torch.tensor(sd["y"][te]))["acc"]
    assert acc == pytest.approx(rows[0]["variants"]["split"]["rules"]["val_acc"]["test_acc"])


def _write_fake_unit(study, protocol, task, arm, params, split, variants):
    key = gap.unit_key(study, protocol, task, arm, gap.cid(params), split)
    row = dict(study=study, protocol=protocol, task=task, arm=arm, origin=gap.ARMS[arm][0], spec=gap.ARMS[arm][1],
               params=params, cid=gap.cid(params), split=gap.split_name(protocol, split), split_value=split, seed=split,
               device="cpu", status=gap.STATUS, data_source="synthetic", variants=variants)
    with tracking.open_run(key, config=dict(fake=True, run=key.run_id)) as run:
        run.log_record("row", gap.records.ordered(row))


def _rule(test_acc, crit_name=None, crit=None, epoch=3):
    e = dict(epoch=epoch, value=crit if crit is not None else test_acc, stopped=True, test_acc=test_acc,
             test_loss=0.5, val_acc=None, val_loss=None, patterns=None)
    if crit_name:
        e[crit_name] = crit
    return e


def test_summary_tables_from_synthetic_units(tmp_path, monkeypatch):
    _runs(tmp_path, monkeypatch)
    study = "p25sum"
    # paper protocol, zebra, two folds; p25 with two configurations, p25_softmax and ac_like with one each
    g = gap.arm_grid("p25")
    acc = {("p25", 0): {"f0": (1.0, 0.9, 0.8, 0.7), "f1": (0.9, 0.9, 0.7, 0.6)},  # full, split-test, val, val-test
           ("p25", 1): {"f0": (0.95, 0.95, 0.9, 0.9), "f1": (0.95, 0.85, 0.9, 0.8)},
           ("p25_softmax", 0): {"f0": (0.8, 0.8, 0.8, 0.6), "f1": (0.7, 0.7, 0.8, 0.5)},
           ("ac_like", 0): {"f0": (0.6, 0.6, 0.6, 0.5), "f1": (0.6, 0.6, 0.6, 0.4)}}
    for (arm, i), per in acc.items():
        params = gap.arm_grid(arm)[i]
        for s, (full, split_test, val, val_test) in per.items():
            variants = {"full": dict(rules={"test_acc": _rule(full)}, epochs_run=10),
                        "split": dict(rules={"test_acc": _rule(split_test),
                                             "val_acc": _rule(val_test, "val_acc", val),
                                             "val_loss": _rule(val_test, "val_loss", 1 - val)}, epochs_run=10)}
            _write_fake_unit(study, "paper", "zebra", arm, params, int(s[1:]), variants)
    out, missing = gap.summarize(study, tmp_path / "out")
    assert missing > 0  # most arms/configurations absent: INCOMPLETE, files still written
    text = (out / "summary.md").read_text()
    assert "INCOMPLETE" in text and "exploratory" in text
    import csv
    arms = {(r["arm"], r["reading"]): r for r in csv.DictReader((out / "arms.csv").open())}
    # paper_i: configuration by mean full accuracy -> p25 config 0 (0.95) ties config 1 (0.95): first in grid order
    assert arms[("p25", "paper_i")]["cid"] == gap.cid(g[0]) and float(arms[("p25", "paper_i")]["mean"]) == pytest.approx(0.95)
    # honest_ii: configuration by mean validation accuracy -> config 1 (0.9), test 0.85
    assert arms[("p25", "honest_ii")]["cid"] == gap.cid(g[1])
    assert float(arms[("p25", "honest_ii")]["mean"]) == pytest.approx(0.85)
    sel = {r["arm"]: r for r in csv.DictReader((out / "selection_effect.csv").open())}
    # paper_i_split picks config 1 (0.9 mean) as well: selection = 0.9 - 0.85, case base = 0.95 - 0.9
    assert float(sel["p25"]["selection_mean"]) == pytest.approx(0.05)
    assert float(sel["p25"]["case_base_mean"]) == pytest.approx(0.05)
    sw = [r for r in csv.DictReader((out / "switches.csv").open()) if r["reading"] == "paper_i"]
    act = [r for r in sw if r["end"] == "p25" and r["switch"] == "act"][0]
    assert float(act["diff_mean"]) == pytest.approx(0.75 - 0.95)  # p25_softmax (0.8, 0.7) - p25 config 0 (1.0, 0.9)
    assert int(act["diff_down"]) == 2
    allrow = [r for r in sw if r["end"] == "p25" and r["switch"] == "all"][0]
    assert float(allrow["diff_mean"]) == pytest.approx(0.6 - 0.95)
    mech = [r for r in csv.DictReader((out / "mechanical_reading.csv").open()) if r["reading"] == "paper_i"]
    assert mech and mech[0]["switch"] == "act"
    t2 = [r for r in csv.DictReader((out / "table2.csv").open())]
    assert t2 and float(t2[0]["table2"]) == pytest.approx(0.945)  # zebra w=1 k=1


def _cfg(arm, **want):
    return [p for p in gap.arm_grid(arm) if all(p[k] == v for k, v in want.items())][0]


def test_configuration_matched_switch_table(tmp_path, monkeypatch):
    _runs(tmp_path, monkeypatch)
    study = "p25match"
    shared = dict(S=1, lr=1e-2)
    units = [  # (arm, params, test accuracy on f0, f1)
        ("p25", _cfg("p25", k=1, batch=100, **shared), 0.9, 0.8),
        ("p25", _cfg("p25", k=5, batch=100, **shared), 0.7, 0.6),
        ("p25_loo", _cfg("p25_loo", k=1, batch=100, **shared), 0.8, 0.8),
        ("p25_loo", _cfg("p25_loo", k=5, batch=100, **shared), 0.9, 0.9),
        ("p25_loo", _cfg("p25_loo", k=1, batch=32, **shared), 0.1, 0.1),  # no p25 unit at batch 32: unmatched
        ("p25_softmax", _cfg("p25_softmax", tau=0.5, batch=100, **shared), 0.75, 0.75),
        ("ac_like", _cfg("ac_like", tau=1.0, **shared), 0.5, 0.5),
        ("ac_like", _cfg("ac_like", tau=0.5, **shared), 0.6, 0.6),
        ("ac_sigmoid", _cfg("ac_sigmoid", **shared), 0.7, 0.7),
    ]
    for arm, params, a0, a1 in units:
        for split, acc in ((0, a0), (1, a1)):
            variants = {"full": dict(rules={"test_acc": _rule(acc), "test_acc_p100": _rule(acc - 0.05)}, epochs_run=9)}
            _write_fake_unit(study, "paper", "zebra", arm, params, split, variants)
    out, _ = gap.summarize(study, tmp_path / "out")
    import csv
    rows = list(csv.DictReader((out / "switches_matched.csv").open()))
    assert "4b. One switch at a time, configuration-matched" in (out / "summary.md").read_text()
    for reading in ("paper_i", "paper_i_p100"):  # a shift common to both arms cancels
        m = [r for r in rows if r["reading"] == reading]
        loo = sorted((r for r in m if r["switch"] == "loo"), key=lambda r: r["k_origin"])
        assert [(r["k_origin"], r["k_arm"], r["batch"]) for r in loo] == [("1", "1", "100"), ("5", "5", "100")]
        assert float(loo[0]["diff_mean"]) == pytest.approx(-0.05)
        assert (int(loo[0]["diff_up"]), int(loo[0]["diff_tie"]), int(loo[0]["diff_down"])) == (0, 1, 1)
        assert float(loo[1]["diff_mean"]) == pytest.approx(0.25)
        # softmax arm: each tau against each k of p25 (k has no effect under softmax)
        sm = sorted((r for r in m if r["switch"] == "act" and r["end"] == "p25"), key=lambda r: r["k_origin"])
        assert [(r["k_origin"], r["k_arm"], r["tau_arm"]) for r in sm] == [("1", "-", "0.5"), ("5", "-", "0.5")]
        assert [float(r["diff_mean"]) for r in sm] == pytest.approx([-0.1, 0.1])
        # ac end: each tau of ac_like against the sigmoid arm (tau has no effect there)
        ac = sorted((r for r in m if r["switch"] == "act" and r["end"] == "ac"), key=lambda r: r["tau_origin"])
        assert [(r["tau_origin"], r["tau_arm"]) for r in ac] == [("0.5", "-"), ("1.0", "-")]
        assert [float(r["diff_mean"]) for r in ac] == pytest.approx([0.1, 0.2])
        assert len(m) == 6  # the batch-32 p25_loo unit has no p25 partner
    # the configuration-selected table mixes configurations: p25 picks k = 1, p25_loo picks k = 5
    sw = [r for r in csv.DictReader((out / "switches.csv").open()) if r["reading"] == "paper_i" and r["switch"] == "loo"]
    assert float(sw[0]["diff_mean"]) == pytest.approx(0.9 - 0.85)


# ----------------------------------------------------------------------------- hlr arm (added 2026-12-16)


def test_hlr_arm_and_grid():
    assert gap.HLR_ARMS == ("ac_lowtau_hlr",) and list(gap.ARMS)[-1] == "ac_lowtau_hlr"
    assert gap.ARMS["ac_lowtau_hlr"] == ("ac", p25.AC_END)   # every switch at the ac end: standardised inputs
    assert p25.AC_END["scale"] != "raw"
    g = gap.arm_grid("ac_lowtau_hlr")
    assert len(g) == 8 and gap.active_hparams("ac_lowtau_hlr") == ("S", "lr", "batch", "tau")
    assert {(p["S"], p["tau"], p["lr"], p["batch"], p["k"]) for p in g} == {
        (S, t, lr, 64, gap.FIXED_K) for S in (1, 4) for t in (0.05, 0.1) for lr in (0.05, 0.1)}
    others = {gap.cid(p) for a in ("ac_lowtau", "ac_like") for p in gap.arm_grid(a)}
    assert not {gap.cid(p) for p in g} & others
    doc = json.loads((gap.PACK / "arms.json").read_text())
    assert doc["hlr"]["arms"] == ["ac_lowtau_hlr"] and doc["hlr"]["tasks"] == ["zebra", "zebra_special"]
    assert doc["arms"]["ac_lowtau_hlr"]["configurations"] == [gap.cid(p) for p in g]
    # the earlier lowtau entry is unchanged (ARM_TAU does not list the new arm)
    assert doc["lowtau"]["tau_arms"] == ["ac_lowtau", "ac_lowtau_ce"]


def test_hlr_summary_subsection_on_synthetic_units(tmp_path, monkeypatch):
    import csv
    _runs(tmp_path, monkeypatch)
    study = "p25hlr"
    units = [  # (arm, params, test accuracy on f0, f1), paper protocol, zebra, full variant only
        ("ac_like", _cfg("ac_like", S=1, lr=1e-2, tau=0.25), 0.6, 0.7),
        ("ac_lowtau", _cfg("ac_lowtau", S=1, lr=1e-2, tau=0.05), 0.7, 0.7),
        ("ac_lowtau", _cfg("ac_lowtau", S=4, lr=1e-3, tau=0.1), 0.6, 0.6),
        ("ac_lowtau_hlr", _cfg("ac_lowtau_hlr", S=1, lr=0.05, tau=0.05), 1.0, 0.9),
        ("ac_lowtau_hlr", _cfg("ac_lowtau_hlr", S=4, lr=0.05, tau=0.05), 0.9, 0.9),
        ("ac_lowtau_hlr", _cfg("ac_lowtau_hlr", S=1, lr=0.1, tau=0.1), 0.8, 0.8),
    ]
    for arm, params, a0, a1 in units:
        for split, acc in ((0, a0), (1, a1)):
            variants = {"full": dict(rules={"test_acc": _rule(acc), "test_acc_p100": _rule(acc)}, epochs_run=9)}
            _write_fake_unit(study, "paper", "zebra", arm, params, split, variants)
    out, missing = gap.summarize(study, tmp_path / "out")
    assert missing > 0
    text = (out / "summary.md").read_text()
    assert "## 8. Low temperature" in text and "### 8c. High learning rate at low temperature" in text
    rows = [r for r in csv.DictReader((out / "lowtau.csv").open()) if r["reading"] == "paper_i"]
    got = {(r["arm"], r["reference"]): r for r in rows if r["arm"] == "ac_lowtau_hlr"}
    assert {ref for _, ref in got} == set(gap.HLR_REFERENCE)
    r = got[("ac_lowtau_hlr", "ac_lowtau")]
    assert (r["arm_tau"], r["arm_lr"]) == ("0.05", "0.05") and (r["reference_tau"], r["reference_lr"]) == ("0.05", "0.01")
    assert float(r["arm_mean"]) == pytest.approx(0.95) and float(r["diff_mean"]) == pytest.approx(0.25)
    assert (int(r["diff_up"]), int(r["diff_tie"]), int(r["diff_down"])) == (2, 0, 0)
    assert got[("ac_lowtau_hlr", "p25")]["reference_cid"] == ""   # no p25 unit: an empty cell
    prof = {(r["arm"], float(r["tau"]), r.get("lr")): r for r in csv.DictReader((out / "lowtau_tau_profile.csv").open())
            if r["reading"] == "paper_i"}
    assert float(prof[("ac_lowtau_hlr", 0.05, "0.05")]["mean"]) == pytest.approx(0.95)   # S1 over S4
    assert float(prof[("ac_lowtau_hlr", 0.1, "0.1")]["mean"]) == pytest.approx(0.8)
    assert float(prof[("ac_lowtau", 0.05, "0.01")]["mean"]) == pytest.approx(0.7)
    comp = list(csv.DictReader((out / "completeness.csv").open()))
    assert {r["batch"] for r in comp if r["arm"] == "ac_lowtau_hlr"} == {"hlr"}
    hl = [r for r in comp if r["arm"] == "ac_lowtau_hlr"]
    assert len(hl) == 1 and int(hl[0]["expected"]) == 8 * 10 and int(hl[0]["complete"]) == 3 * 2
    # without an hlr unit nothing of section 8c is written and the hlr arm is not counted on other tasks
    _write_fake_unit(study, "paper", "iris", "ac_like", _cfg("ac_like", S=1, lr=1e-2, tau=0.25), 0,
                     {"full": dict(rules={"test_acc": _rule(0.5), "test_acc_p100": _rule(0.5)}, epochs_run=9)})
    out2, _ = gap.summarize(study, tmp_path / "out2")
    comp2 = list(csv.DictReader((out2 / "completeness.csv").open()))
    assert not [r for r in comp2 if r["task"] == "iris" and r["arm"] == "ac_lowtau_hlr"]
    # section 1: the hlr row only where the arm has units (zebra), none on iris
    sec1 = (out2 / "summary.md").read_text().split("## 2.")[0]
    zebra_block, iris_block = sec1.split("### zebra ")[1].split("###")[0], sec1.split("### iris ")[1].split("###")[0]
    assert "| ac_lowtau_hlr |" in zebra_block and "| ac_lowtau_hlr |" not in iris_block


def test_hlr_arm_runs_on_the_first_batch_only(monkeypatch):
    calls = []
    monkeypatch.setattr(gap, "split_data", lambda protocol, task, split: None)
    monkeypatch.setattr(gap.records, "check_study", lambda study: None)
    monkeypatch.setattr(gap, "run_unit", lambda study, protocol, task, arm, params, split, **kw:
                        (calls.append((task, arm)) or "rid", False))
    with contextlib.redirect_stdout(io.StringIO()):
        assert gap.main(["run", "--study", "x", "--protocol", "t1", "--tasks", "zebra", "iris", "--arm", "all",
                         "--seeds", "0"]) == 0
    assert ("zebra", "ac_lowtau_hlr") in calls and ("iris", "ac_lowtau_hlr") not in calls
    assert {a for t, a in calls if t == "iris"} == set(gap.LADDER + gap.LOWTAU_ARMS)
    with pytest.raises(SystemExit, match="declared on"):
        gap.main(["run", "--study", "x", "--protocol", "t1", "--tasks", "iris", "--arm", "ac_lowtau_hlr",
                  "--seeds", "0"])
    # timing counts the hlr units on the first-batch tasks only
    n = {a: len(gap.arm_grid(a)) for a in gap.ARMS}
    base = sum(v for a, v in n.items() if a not in gap.HLR_ARMS)
    assert gap.units_per_task("iris")["t1"] == base * len(gap.SEEDS) == gap.units_per_task()["t1"]
    assert gap.units_per_task("zebra")["paper"] == (base + n["ac_lowtau_hlr"]) * len(gap.FOLDS)
