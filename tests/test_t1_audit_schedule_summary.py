"""Schedule comparisons require the same task, seeds and candidate configuration choices."""
import pytest

from tools import t1_audit_schedule_sources as src, t1_audit_schedule_summary as summary


def test_learning_rate_groups_use_validation_and_match_other_axes():
    rows = []
    for lr in (.001, .01):
        for i in (1, 4):
            rows.append(dict(arm="aca_eval", task="classification__iris", seed=50, lr=lr, cid=f"{lr}_{i}",
                             rep="raw", sets=i, tau=.25, lb=.1, loc=None, A=i / 10, B=i / 10, A_loss=.1,
                             B_loss=.1, best=8, ran=49, test_error=1 - i / 10, wrong=10-i))
    winners = src.by_learning_rate(rows)
    assert [r["sets"] for r in winners] == [1, 1]
    assert all(r["candidates"] == 2 for r in winners)
    with pytest.raises(ValueError, match="mismatched"):
        src.by_learning_rate(rows[:-1])


def test_additional_arms_follow_whole_task_trigger():
    rows = [dict(task=t, seed=s, source="t1/seed_study/tail", cid=str(s), clip_fraction=.5 if s==51 else .1,
                 tail=5 if s == 52 and t == "a" else 64) for t in ("a", "b") for s in (50, 51, 52)]
    m = src.manifests(rows)
    assert len(m["selected"]) == len(m["clip5"]) == 6
    assert m["even"] == [["a", s, str(s), "seed_study"] for s in (50, 51, 52)]


def test_per_task_means_and_paired_counts():
    rows = []
    for task in ("classification__iris", "classification__zebra", "regression__yacht"):
        for arm in ("base", "hold", "drop"):
            for seed in (50, 51, 52):
                win = arm == "drop" and "zebra" not in task
                rows.append(dict(task=task, arm=arm, seed=seed, test_error=.1 if win else .2, n=10,
                                 wrong=1 if win else 2, best=1, clip_fraction=.1))
    _, table = summary.aggregate(rows)
    pair = {r["scope"]: r for r in table if r["arm"] == "drop" and r["reference"] == "hold"}
    assert pair["all"]["wtl"] == "2/1/0"
    assert pair["all"]["accuracy_delta_pp"] == pytest.approx(5.)
    assert pair["all"]["rmse_delta"] == pytest.approx(-.1)
    assert pair["cls_no_zebra"]["result"] == pytest.approx(90.)
    assert pair["reg"]["result"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="Missing or inconsistent"):
        summary.aggregate(rows[:-1])
