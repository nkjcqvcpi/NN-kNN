"""Synthetic validation scores and paired errors for the AC-Audit release tables."""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import t1_audit_final_summary as summary  # noqa: E402


def _scores(a, b, loss=1.):
    return dict(A=dict(err=a, loss=loss), B=dict(err=b, loss=loss))


def test_selection_pools_ignore_test_scores_and_allow_missing_optional_arms():
    arms = ("anchor", "bias", "metric", "encoder", "nobias", "nolocal", "none", "soft", "joint")
    scores = {arm: _scores(err, err) for arm, err in zip(arms, (.8, .7, .6, .5, .4, .3, .2, .1, 0.))}
    expected = dict(anchor=("anchor", 1), lr=("encoder", 4), reg=("soft", 5), final=("joint", 9))
    assert summary.select(scores) == expected
    # Swap perfect and disastrous test results while leaving both validation halves alone.
    for best_test in ("anchor", "joint"):
        for arm, record in scores.items():
            record["test"] = dict(err=float(arm != best_test), loss=float(arm != best_test))
        assert summary.select(scores) == expected
    raw_cls = {a: v for a, v in scores.items() if a not in ("encoder", "nolocal", "none")}
    assert summary.select(raw_cls) == dict(anchor=("anchor", 1), lr=("metric", 3),
                                           reg=("soft", 3), final=("joint", 6))


def test_each_policy_reranks_its_own_half_scores():
    # On just anchor/bias the ranks tie, so bias wins on B. Adding soft
    # between them on A and after both on B makes anchor win the full pool.
    scores = dict(anchor=_scores(.1, .4), bias=_scores(.2, .1), soft=_scores(.15, .8))
    assert summary.select(scores) == dict(anchor=("anchor", 1), lr=("bias", 2),
                                          reg=("anchor", 2), final=("anchor", 3))
    # A tied error uses loss and then the declared order, even if names sort differently.
    scores = dict(anchor=_scores(.1, .1, 2.), metric=_scores(.1, .1), bias=_scores(.1, .1))
    assert summary.select(scores)["lr"] == ("metric", 3)
    with pytest.raises(ValueError):
        summary.select({"bias": scores["bias"]})
    with pytest.raises(ValueError):
        summary.select({"anchor": _scores(float("inf"), .1)})


def test_manifests_keep_only_checkpoint_identity_and_selected_arm():
    task = "classification__iris"
    choices = {"capped": "capped", "anchor": "anchor", "lr": "bias", "reg": "anchor", "final": "joint"}
    rows = [dict(task=task, seed=s, arm=policy, selected_arm=arm, source=f"t1/study/{arm}/s{s}",
                 result_digest=f"{arm}-{s}", test_error=.7, wrong=7, val_error=.1, candidates=3)
            for s in (50, 51, 52) for policy, arm in choices.items()]
    entries = summary.manifests(rows)
    assert set(entries) == {"lr", "reg", "final"}
    for policy, selected in entries.items():
        arm = choices[policy]
        assert selected == [dict(task=task, seed=s, arm=arm, source=f"t1/study/{arm}/s{s}",
                                 result_digest=f"{arm}-{s}") for s in (50, 51, 52)]
    assert summary.manifests([dict(r, test_error=0., wrong=0) for r in rows]) == entries


@pytest.fixture
def cells():
    rows = []
    for task, n, changed, final in (
        ("classification__iris", 10, False, (0., .1, .2)),
        ("classification__tabarena_363681", 1000, True, (.4, .4, .4)),
        ("classification__zebra", 20, False, (.2, .2, .2)),
        ("classification__zebra_special", 40, False, (.1, .1, .1)),
        ("regression__yacht", 10, False, (.1, .2, .3)),
        ("regression__tabarena_363631", 800, True, (.1, .1, .1)),
    ):
        for arm in ("capped", "anchor", "lr", "reg", "final"):
            for i, seed in enumerate((50, 51, 52)):
                err = final[i] if arm == "final" else .2
                winner = ("metric", "soft", "joint")[i] if arm == "final" else "anchor"
                scale = 2. if changed and task.startswith("regression") and arm != "capped" else 1.
                rows.append(dict(task=task, seed=seed, arm=arm, selected_arm=winner, n=n, cap_changed=changed,
                                 val_error=.3, test_error=err, test_error_native=err / scale,
                                 wrong=round(n * err) if task.startswith("classification") else None))
    return rows


def test_aggregate_weights_tasks_equally_and_keeps_metrics_separate(cells):
    per_task, summary_rows = summary.aggregate(list(reversed(cells)))
    assert len(per_task) == 6 * 5
    iris = next(r for r in per_task if r["task"] == "classification__iris" and r["arm"] == "final")
    assert iris["selected_arms"] == "metric/soft/joint"
    assert iris["test_error_mean"] == pytest.approx(.1)
    assert iris["accuracy_pct"] == pytest.approx(90.)
    by = {r["scope"]: r for r in summary_rows if r["arm"] == "final" and r["reference"] == "capped"}
    assert by["all"]["wtl"] == "3/2/1"
    assert by["all"]["accuracy_pct"] == pytest.approx(80.)
    assert by["all"]["rmse"] == pytest.approx(.15)
    assert by["all"]["reference_accuracy_pct"] == pytest.approx(80.)
    assert by["all"]["reference_rmse"] == pytest.approx(.2)
    assert by["all"]["val_accuracy_pct"] == pytest.approx(70.)
    assert by["all"]["val_rmse"] == pytest.approx(.3)
    # Iris and 363681 get the same weight despite a 100-fold difference in test rows.
    assert by["cls12"]["accuracy_pct"] == pytest.approx(75.)
    assert by["cls12"]["rmse"] is None
    assert by["reg15"]["accuracy_pct"] is None
    assert by["cls14"]["wtl"] == "2/1/1"
    assert by["reg15"]["wtl"] == "1/1/0"
    assert by["no_zebra"]["wtl"] == "2/1/1"
    assert by["cap5"]["wtl"] == "1/0/1"
    assert by["nochange24"]["wtl"] == "2/2/0"
    assert by["cls12"]["accuracy_delta_pp"] == pytest.approx(-5.)
    assert by["cls12"]["rmse_delta"] is None
    assert by["all"]["rmse_delta"] == pytest.approx(-.05)
    assert all("gmr" not in r for r in summary_rows)



@pytest.mark.parametrize("bad", ["duplicate", "missing_seed", "missing_policy", "wrong_seed", "changed_cap"])
def test_aggregate_rejects_invalid_pairings(cells, bad):
    if bad == "duplicate":
        cells.append(dict(cells[0]))
    elif bad == "missing_seed":
        cells.pop()
    elif bad == "missing_policy":
        cells = [r for r in cells if r["arm"] != "lr"]
    elif bad == "wrong_seed":
        cells[-1]["seed"] = 53
    else:
        cells[-1]["cap_changed"] = False
    with pytest.raises(ValueError):
        summary.aggregate(cells)
