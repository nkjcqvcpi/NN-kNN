"""Stage 2 round 9 of the SOTA-gap plan (DECLARATION section 19: the matched all-case retest; arms ac_eval, aca_eval,
ac_lt, aca_lt, aca_cut, aca_s1 ... aca_s32). The data tests use small synthetic data and tiny budgets; the configuration
files and the audit's per-task penalties are read, no dataset or recorded run is (exploratory, our choice, not a PI
decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import io
import json
import math
from types import SimpleNamespace

import pytest

from test_t1_sota_stage1_20261213 import BASE, _fake_xy, _quiet, fake  # noqa: F401
from test_t1_sota_stage1_r3_20261213 import FROZEN_SHA256
from test_t1_sota_stage2_20261214 import BE_PFN, _fake_reader, _small

from model.common import tracking
from model.common.artifacts import config_id
from model.t1 import audit_ablate as aa
from model.t1 import data as data_module
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_audit_ablate as taa
from tools import t1_insert_clean as itc
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1
from tools import t1_sota_stage2 as s2

R9 = ("ac_eval", "aca_eval", "ac_lt", "aca_lt", "aca_cut", "aca_s1", "aca_s4", "aca_s8", "aca_s16", "aca_s32")
R9_F8 = ("acv_s1", "acv_s8", "acv_s16", "acu_s8", "acu_s16")   # priority 4, section 19.7
SMALL = ("classification__balance", "classification__breast_cancer", "classification__digits", "classification__iris",
         "classification__tabarena_363614", "classification__tabarena_363626", "classification__tabarena_363711",
         "classification__wine", "classification__zebra", "classification__zebra_special", "regression__airfoil",
         "regression__body_fat", "regression__diabets", "regression__energy_efficiency",
         "regression__student_performance", "regression__tabarena_363625", "regression__tabarena_363675",
         "regression__yacht")
ZEBRA = ("classification__zebra", "classification__zebra_special")
# the Stage 2 files of rounds 4, 5 and 7 as committed (their units depend on them)
EARLIER = {
    "be_eval.json": "f490200b047baf2d5bf139cb87381a37819d41cfa8a2b6bcf6d61701ab258a13",
    "be_eval_full.json": "c61ff1ae29185463d4647fe0db689a6b50b9000ebbacf9b35bdbbf0038715c87",
    "catboost_eval.json": "fad14955a2a20182fcb9f67fd81d8ed0f17a54d947a58f2b8e665bb99a34ebb4",
    "catboost_eval_full.json": "b079bae7d8791a96e1025fedb2267a135f7dafca5f9109e6cd8f6b7cda87d84b",
    "mnca_eval.json": "41734f2c0c0d0749cbc994d91e40f16484aaeda8c7f0fd717a08128e183a0429",
    "mnca_eval_full.json": "721d0e8a2a410662e19ec91bdada2b068a6a26e2c0c359b3fa137ae509f1bc70",
    "tabm_eval.json": "f389974dadad4bbcb1d0b48c1279db4d17875852a1cc310ddb1b1d8954730810",
    "tabm_eval_full.json": "e5ce379d847a49ab30a60b27ae1f6207f623ad8818736f07a49ae282580373fa",
    "tabpfn8_full.json": "c7064993da0217167a72cdb2455fef3cde4c6c80cc12dbdf4c4cafb0a002d75a",
}
# declared lists and unit configs of the earlier arms, computed before round 9 was added (fake data of the fixture)
DECLARED = {
    "be_eval": "502c410860355909d16b260a6b64708340d906075d874e1d850dfb20079aeccb",
    "mnca_eval": "24b8ce34184c64414e4d57b372e5caeb6fbc476a1367cff8d6b709b51a7e4c69",
    "tabm_eval": "ac30e52a1ff4cba83e9fe6e4275bfbc98b331f44b631984ddeceda962f7dd8ec",
    "catboost_eval": "8d2def80da39653cee151b7e5552059abc1f387a8d291592d664097a0e3e2770",
    "be_eval_full": "502c410860355909d16b260a6b64708340d906075d874e1d850dfb20079aeccb",
    "mnca_eval_full": "24b8ce34184c64414e4d57b372e5caeb6fbc476a1367cff8d6b709b51a7e4c69",
}
REG, CLS, ZEB = "regression__airfoil", "classification__tabarena_363681", "classification__zebra"
UNIT_CONFIG = {
    ("be_eval", REG): "703b1cc3b80f182d3511e2289c7a06d82b89d8dff80f2888cbfb6897b6980e21",
    ("mnca_eval", REG): "ef1527068b69de4ba92a24a79430221b021c02136cb411a960979d231a29e376",
    ("be_eval", CLS): "917eb4ae9235d7bb30d0f3cd662f0da92cd5d326e57827a242a635a176ad76fd",
    ("mnca_eval", CLS): "e59fb8a23f537619207ff936aeeabfd847293fb3b90a059a44b89a06740bf30c",
}
BE_KEY = "t1/st/{}/nnknn_be/s2e/c1309d4616b790c3/s50"   # the first be_eval.json id


def _h(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


@pytest.fixture
def fake9(monkeypatch, tmp_path):
    """Three tasks (zebra, airfoil, tabarena_363681 by name) with fake data and a temporary run root, as the Stage 1
    fixture ``fake``; the round-9 task rules see the real size table (zebra and airfoil are small, 363681 is not)."""
    xy = {t: _fake_xy(t) for t in ("classification", "regression")}
    monkeypatch.setattr(data_module, "_load_raw", lambda name, task, seed: (xy[task][0].copy(), xy[task][1].copy(), {}))
    cfg = {}
    for stem in (REG, CLS, ZEB):
        ds = {"name": "fake", "task_type": sg.task_type_of(stem)}
        cfg[stem] = dict(dataset=ds, splits={"test_frac": .2, "val_frac": .2}, params=dict(BASE),
                         candidate_id=config_id(dict(BASE)), epochs=4, patience=2, torch_threads=1)
    monkeypatch.setattr(itc, "task_config", lambda s: cfg[s])

    @functools.cache
    def load(stem, seed):
        return data_module.make_splits("fake", sg.task_type_of(stem), int(seed), test_frac=.2, val_frac=.2)
    monkeypatch.setattr(tsg, "load_data", load)
    monkeypatch.setattr(tsg, "stems", lambda: (CLS, ZEB, REG))
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    return SimpleNamespace(load=load, root=root, tmp=tmp_path)


def _tiny9(monkeypatch, n=2):
    """Round-9 arms on their first ``n`` grid points, 2 epochs, patience 1."""
    real = s2.r9_file.__wrapped__
    monkeypatch.setattr(s2, "r9_file", functools.cache(lambda arm: (real(arm)[0][:n], real(arm)[1])))
    monkeypatch.setattr(s2, "R9_EPOCHS", 2)
    monkeypatch.setattr(s2, "R9_PATIENCE", 1)


# --------------------------------------------------------------------------- the arm table (real configurations)


def test_round9_arm_table_grids_and_tasks():
    assert s2.R9_CORE == R9 and set(R9) <= set(s2.round9_arms())
    assert s2.small_tasks() == SMALL   # n_train <= 1100 in t1_audit_ablate.SIZES (18 tasks, digits at 1077 included)
    assert all(taa.SIZES[t][0] <= 1100 for t in SMALL) and all(taa.SIZES[t][0] > 1100 for t in tsg.stems()
                                                                 if t not in SMALL)
    assert s2.AUDIT_SLOW == taa.SLOW_ALL
    stages = set()
    for arm in R9:
        a = s2.ARMS[arm]
        assert a["round"] == 9 and a["device"] == "cpu" and a["kind"] == "r9_eval" and s2.is_r9(arm)
        assert a["stage"] == f"s9_{arm}" and not s2.is_full(arm) and not s2.is_native(arm)
        stages.add((a["family"], a["stage"]))
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"{arm}.json").read_text())
        assert doc["declaration"].endswith("#19") and doc["eval_seeds"] == [50, 51, 52]
        assert doc["training"]["epochs"] == 300 and doc["training"]["patience"] == 40
        assert doc["training"]["torch_threads"] == 1 and doc["selection"]["top"] == 5
        assert doc["tasks"] == list(s2.arm_tasks(arm))
        assert doc["n_units"] == len(doc["tasks"]) * 3 * len(doc["configs"])
    assert len(stages) == len(R9)   # every arm its own unit directory
    # task sets
    assert all(len(s2.arm_tasks(a)) == 29 for a in ("ac_eval", "aca_eval"))
    assert all(s2.arm_tasks(a) == SMALL for a in ("ac_lt", "aca_lt") + tuple(f"aca_s{k}" for k in s2.SET_COUNTS))
    assert s2.arm_tasks("aca_cut") == ZEBRA
    # families
    assert s2.ARMS["ac_eval"]["family"] == s2.ARMS["ac_lt"]["family"] == "nnknn_ac"
    assert s2.ARMS["aca_cut"]["family"] == "nnknn_aa_all"
    assert all(s2.ARMS[a]["family"] == "nnknn_aa_all_i" for a in R9 if a.startswith("aca") and a != "aca_cut")
    assert aa.FAMILIES["nnknn_aa_all"]["switches"] == dict(aa.FAMILIES["nnknn_aa_all_i"]["switches"],
                                                           loo="id_or_distance")
    # ac_eval: the 32 points and ids of stage1/ac.json, in order; aca_eval: the same points plus penalties
    assert s2.declared("ac_eval", REG) == s2.declared("ac_eval") == s1.declared("ac")
    assert len(s2.declared("ac_eval")) == 32
    grid = [p for _, p in s1.declared("ac")]
    for stem in (REG, ZEB):
        got = s2.declared("aca_eval", stem)
        assert [{k: v for k, v in p.items() if k not in s2.LAMBDA_KEYS} for _, p in got] == grid
        assert all(cid == config_id(p) for cid, p in got)
    # the low-temperature grid (36) and the set-count grids (6 each)
    lt = s2.r9_grid("ac_lt")
    assert lt == s2.r9_grid("aca_lt") == s2.r9_grid("aca_cut") and len(lt) == 36
    assert {(p["lr_case"], p["glocal_fw_set_num"], p["tau"], p["representation"]) for p in lt} == {
        (lr, k, t, r) for lr in (0.01, 0.05, 0.1) for k in (1, 4, 16) for t in (0.05, 0.5) for r in ("raw", "mlp")}
    assert lt[-1] == dict(pre_topk_mask=False, representation="mlp", top_k=10, lr_case=0.1, glocal_fw_set_num=16,
                          tau=0.5)
    for k in s2.SET_COUNTS:
        g = s2.r9_grid(f"aca_s{k}")
        assert len(g) == 6 and {p["glocal_fw_set_num"] for p in g} == {k} and {p["representation"] for p in g} == {"raw"}
        assert {(p["tau"], p["lr_case"]) for p in g} == {(t, lr) for t in (0.05, 0.25, 1.0) for lr in (0.01, 0.05)}
    # ac_eval's units never share a path with the Stage 1 ac units
    k = s2.unit_key("st", "ac_eval", REG, s1.declared("ac")[0][0], 50)
    assert "s9_ac_eval" in k.run_id and k.run_id != s1.screen_key("st", "ac", REG, s1.declared("ac")[0][0], 50).run_id


def test_per_task_parameters_validate_with_the_audit_check():
    # one classification and one regression task as the audit recorded them (configs/t1/audit_ablate_20261208)
    assert s2.task_lambdas("classification__wine") == {"lambda_case_bias": 10.0}
    assert s2.task_lambdas("regression__yacht") == {"lambda_case_bias": 0.1, "lambda_expdist": 0.1}
    assert s2.task_lambdas("classification__zebra") == {"lambda_case_bias": 1.0}
    assert s2.task_lambdas("classification__zebra_special") == {"lambda_case_bias": 10.0}
    for arm in R9:
        fam = s2.ARMS[arm]["family"]
        for stem in s2.arm_tasks(arm):
            task = sg.task_type_of(stem)
            for cid, p in s2.declared(arm, stem):
                if s2.ARMS[arm]["lambdas"]:
                    aa.check_parameters(fam, p, task)   # raises on a missing / extra key or a non-positive lambda
                    assert {k: p[k] for k in s2.LAMBDA_KEYS if k in p} == s2.task_lambdas(stem)
                else:
                    assert set(p) == set(s1.AC_GRID)
                assert cid == config_id(p) and s2.grid_cid_of(p) == config_id(
                    {k: v for k, v in p.items() if k not in s2.LAMBDA_KEYS})
    # aca_cut takes aca_lt's penalties; on the Zebra tasks they equal the audit's own nnknn_aa_all entry
    import yaml
    for stem in ZEBRA:
        g = yaml.safe_load((tsg.REPO / s2.AUDIT_PACK / f"{stem}__p2.yaml").read_text())["grids"]["nnknn_aa_all"]
        assert g["lambda_case_bias"] == [s2.task_lambdas(stem)["lambda_case_bias"]]
        assert [p for _, p in s2.declared("aca_cut", stem)] == [p for _, p in s2.declared("aca_lt", stem)]
    with pytest.raises(ValueError, match="per-task"):
        s2.declared("aca_eval")
    with pytest.raises(ValueError, match="per-task"):
        s2.declared("aca_cut", "regression__yacht")


def test_earlier_files_declared_lists_and_configs_check_unchanged():
    for name, sha in dict(FROZEN_SHA256, **{"be_pfn.json": BE_PFN}).items():
        assert hashlib.sha256((tsg.PACK / s1.STAGE1_DIR / name).read_bytes()).hexdigest() == sha, name
    for name, sha in EARLIER.items():
        assert hashlib.sha256((tsg.PACK / s2.STAGE2_DIR / name).read_bytes()).hexdigest() == sha, name
    for arm, sha in DECLARED.items():
        assert _h(list(s2.declared(arm))) == sha, arm
    be_eval = tsg.PACK / s2.STAGE2_DIR / "be_eval.json"
    assert s2.config_files() == {be_eval: be_eval.read_text()}
    assert {p.name for p in s2.config_files(rounds=(4, 5, 7))} == set(EARLIER)
    r9 = s2.config_files(rounds=(9,))
    assert {p.name for p in r9} == {f"{a}.json" for a in R9 + R9_F8}
    for path, text in r9.items():
        assert path.read_text() == text, path.name
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0
    assert s2.LINES == ("be_eval_top5", "be_eval_pick1") and s2.PROTOCOL_STAGE2["declaration"].endswith("#14")
    assert not set(R9) & set(s1.ARMS)


def test_earlier_unit_configs_unchanged(fake):
    for stem in (REG, CLS):
        data = tsg.load_data(stem, 50)
        cid, p = s2.declared("be_eval")[0]
        assert _h(s2.unit_config("be_eval", stem, cid, p, 50, data)) == UNIT_CONFIG[("be_eval", stem)]
        assert s2.unit_key("st", "be_eval", stem, cid, 50).run_id == BE_KEY.format(stem)
        cid, p = s2.declared("mnca_eval")[0]
        assert _h(s2.native_unit_config("mnca_eval", stem, cid, p, 50, data)) == UNIT_CONFIG[("mnca_eval", stem)]


def test_an_extra_family_arm_is_one_entry(monkeypatch):
    monkeypatch.setattr(s2, "ARMS", dict(s2.ARMS))
    before = s2.r9_document("aca_s8")
    s2.add_r9("acx_s8", "nnknn_acx", "sets", "small", sets=8, lambdas=True, priority=5,
              pairs=[dict(vs="aca_s8", lines=("top5", "pick1"), rule=0.98, label="test pair")],
              role="test only")
    assert s2.round9_arms()[-1] == "acx_s8" and s2.ARMS["acx_s8"]["stage"] == "s9_acx_s8"
    assert ("acx_s8_pick1", "aca_s8_pick1", 0.98, "test pair") in s2.r9_pairs()
    assert s2.r9_document("aca_s8") == before   # an added arm never changes a declared file
    assert len(s2.declared("acx_s8", "classification__iris")) == 6
    assert s2.ARMS["acx_s8"]["slow"] == s2.AUDIT_SLOW


# --------------------------------------------------------------------------- jobs and cost


def test_jobs_lines_cover_every_unit_once_on_the_cpu():
    for arm in R9:
        lines = s2.job_lines(arm)
        assert len({j["name"] for j in lines}) == len(lines)
        cover = {}
        for j in lines:
            a = j["argv"]
            assert a[a.index("--arm") + 1] == arm and a[-4:] == ["--device", "cpu", "--threads", "1"]
            assert j["est_seconds"] <= max(s2.CHUNK_SECONDS_R9, s2.r9_unit_seconds(arm, a[a.index("--tasks") + 1]) + 1)
            lo, hi = map(int, a[a.index("--configs") + 1].split(":"))
            cover.setdefault((a[a.index("--tasks") + 1], a[a.index("--seeds") + 1]), []).extend(range(lo, hi))
        n = len(s2.r9_grid(arm))
        assert set(cover) == {(t, str(s)) for t in s2.arm_tasks(arm) for s in sg.EVAL_SEEDS}
        assert all(sorted(v) == list(range(n)) for v in cover.values())
        c = s2.r9_cost(arm)
        assert c["units"] == len(s2.arm_tasks(arm)) * 3 * n and c["lines"] == len(lines)
        assert c["cpu_hours"] == pytest.approx(sum(j["est_seconds"] for j in lines) / 3600, rel=1e-2)
        (t,) = s2.job_lines(arm, timing=True)
        assert t["argv"][2] == "timing" and t["argv"][-2:] == ["--device", "cpu"]
        assert s2.r9_timing_task(arm) in s2.arm_tasks(arm)
    # the audited families cost 1.6 x an nnknn_ac fit; ac_eval matches the Stage 1 CPU formula
    assert s2.r9_unit_seconds("ac_eval", REG) == pytest.approx(s1.config_seconds("ac", REG))
    assert s2.r9_unit_seconds("aca_eval", REG) == pytest.approx(1.6 * s1.config_seconds("ac", REG))
    assert "unmeasured" in s2.r9_cost_note("aca_lt") and "lr_case 0.1" in s2.r9_cost_note("aca_lt")
    assert "32 sets" in s2.r9_cost_note("aca_s32")
    with pytest.raises(SystemExit, match="only"):
        s2.job_lines("aca_cut", tasks=[REG])
    with pytest.raises(SystemExit, match="only"):
        s2.job_lines("aca_lt", tasks=["regression__tabarena_363705"])


# --------------------------------------------------------------------------- units, divergence, summary (fake data)


def test_a_fit_stopped_by_non_finite_values_is_an_inf_unit(fake9, monkeypatch):
    _tiny9(monkeypatch)
    cid, p = s2.declared("aca_eval", REG)[0]
    real = s1.fit_family

    def nan_fit(*a, **k):
        raise RuntimeError("loss is nan")
    monkeypatch.setattr(s1, "fit_family", nan_fit)
    with _quiet():
        u = s2.run_r9_unit("d9", "aca_eval", REG, cid, p, 50)
    sc = records.unordered(u.record("scores"))
    assert all(math.isinf(sc[r]["err"]) for r in ("all", "A", "B", "test"))
    assert "nan" in records.unordered(u.record("row"))["diverged"]

    def no_criterion(*a, **k):
        model, info = real(*a, **k)
        return model, dict(info, best_val=math.inf)
    monkeypatch.setattr(s1, "fit_family", no_criterion)
    with _quiet():
        u = s2.run_r9_unit("d9", "aca_eval", REG, cid, p, 51)
    assert records.unordered(u.record("row"))["diverged"] == "no finite validation criterion"
    assert math.isinf(records.unordered(u.record("scores"))["test"]["err"])

    def broken(*a, **k):
        raise RuntimeError("shape mismatch")
    monkeypatch.setattr(s1, "fit_family", broken)
    with pytest.raises(RuntimeError, match="shape"), _quiet():
        s2.run_r9_unit("d9", "aca_eval", REG, cid, p, 52)


def _csv(path):
    return list(csv.DictReader(path.open()))


def test_round9_end_to_end_and_summary(fake9, monkeypatch, tmp_path):
    _tiny9(monkeypatch)
    _small(monkeypatch, n=2)
    study = "s9_test"
    def err():
        return contextlib.redirect_stderr(io.StringIO())
    with pytest.raises(SystemExit, match="evaluation seeds"):
        tsg.main(["run", "--arm", "ac_eval", "--study", study, "--tasks", REG, "--seeds", "20"])
    with pytest.raises(SystemExit, match="only"), err():
        tsg.main(["run", "--arm", "aca_cut", "--study", study, "--tasks", REG])
    with pytest.raises(SystemExit, match="CPU arm"), err():
        tsg.main(["run", "--arm", "aca_lt", "--study", study, "--tasks", REG, "--device", "cuda"])
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm, tasks in (("ac_eval", [ZEB, REG]), ("aca_eval", [ZEB, REG]), ("aca_lt", [ZEB, REG]),
                           ("aca_cut", [ZEB])):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        assert tsg.main(["run", "--arm", "be_eval", "--study", study, "--tasks", ZEB, REG, "--device", "cpu"]) == 0
    # the units: their own stage, the declared parameters (with the task's penalties), test predictions
    for arm in ("ac_eval", "aca_eval", "aca_lt"):
        for stem in (ZEB, REG):
            for s in sg.EVAL_SEEDS:
                for cid, p in s2.declared(arm, stem):
                    u = tracking.load_unit(s2.unit_key(study, arm, stem, cid, s), config=None, arrays=True)
                    assert u.config["protocol"]["declaration"].endswith("#19") and u.config["parameters"] == p
                    assert u.config["stage"] == f"s9_{arm}" and u.config["torch_threads"] == 1
                    assert u.array("test_prediction").shape[0] == len(tsg.load_data(stem, s).y_test)
                    row = records.unordered(u.record("row"))
                    assert row["device"] == "cpu" and row["threads"] == 1 and row["fit_seconds"] > 0
    u = tracking.load_unit(s2.unit_key(study, "aca_eval", REG, s2.declared("aca_eval", REG)[0][0], 50), config=None)
    assert u.config["parameters"]["lambda_expdist"] == s2.task_lambdas(REG)["lambda_expdist"]

    readers = dict(s2.READERS, ac=_fake_reader(), ac_rf=_fake_reader(offset=0.1))
    monkeypatch.setattr(s2, "READERS", readers)
    out = tmp_path / "out"
    with contextlib.redirect_stderr(io.StringIO()):
        rc = s2.summarize(study, out, tasks=[ZEB, REG], baselines=["ac", "ac_rf"])
    assert rc == 0
    # the earlier tables keep their pinned scopes; round 9 has its own files
    assert {c["scope"] for c in _csv(out / "comparisons.csv")} == {"all", "classification", "regression",
                                                                    "tasks not used in development"}
    comps = _csv(out / "r9_comparisons.csv")
    got = {(c["A"], c["B"], c["scope"]): c for c in comps}
    assert {"all", "without zebra", "seed 50", "seed 51", "seed 52", "classification", "regression",
            "tasks not used in development"} == {c["scope"] for c in comps}
    assert got[("ac_eval_top5", "be_eval_top5", "all")]["tasks"] == "2"
    assert got[("ac_eval_top5", "be_eval_top5", "without zebra")]["tasks"] == "1"
    assert got[("ac_eval_pick1", "be_eval_pick1", "seed 51")]["seeds"] == "51"
    assert got[("aca_eval_top5", "ac_eval_top5", "all")]["tasks"] == "2"
    assert got[("aca_eval_pick1", "ac_rf", "all")]["tasks"] == "2"
    assert got[("aca_lt_pick1", "ac", "all")]["tasks"] == "2"
    assert got[("aca_cut_pick1", "aca_lt_pick1", "all")]["tasks"] == "1"
    assert got[("aca_cut_pick1", "aca_lt_pick1", "without zebra")]["tasks"] == "0"
    assert got[("be_eval_top5", "ac_eval_top5", "all")]["label"].startswith("F2")
    assert got[("aca_s1_pick1", "aca_s4_pick1", "all")]["tasks"] == "0"   # absent arms: absent rows
    assert got[("aca_s1_pick1", "aca_s4_pick1", "all")]["verdict"] == "incomplete"
    # a comparison row equals the earlier code's on the same cells
    cells = {}
    for c in _csv(out / "r9_cells.csv") + _csv(out / "cells.csv"):
        cells.setdefault((c["arm"], c["task"]), {})[int(c["seed"])] = dict(
            test_error=float(c["test_error"]), n=int(c["n"]), wrong=int(c["wrong"]) if c["wrong"] else None)
    ref = s2.comparison(cells, "aca_eval_top5", "be_eval_top5", [ZEB, REG], "all")
    assert float(got[("aca_eval_top5", "be_eval_top5", "all")]["gmr"]) == pytest.approx(ref["gmr"])
    # Zebra table: per seed, every line's error and predicted class counts, the test labels
    zeb = _csv(out / "r9_zebra.csv")
    lines = {z["line"] for z in zeb}
    assert {"ac_eval_top5", "aca_eval_pick1", "aca_cut_pick1", "be_eval_top5", "ac (recorded)", "test labels"} <= lines
    for z in zeb:
        if z["line"] not in ("ac (recorded)", "test labels"):
            counts = [int(x.split(":")[1]) for x in z["predicted"].split()]
            assert sum(counts) == int(z["n"])
    # cutoff pairs: same grid point and seed
    cut = _csv(out / "r9_cut.csv")
    assert len(cut) == 2 * 3 and all(0.0 <= float(c["agreement"]) <= 1.0 for c in cut)
    # selections, tallies, fit cost
    sel = _csv(out / "r9_selected.csv")
    assert {s["line"] for s in sel} >= {"ac_eval_pick1", "aca_lt_top5"}
    assert all(s["tau"] and s["lr_case"] and s["glocal_fw_set_num"] and s["representation"] for s in sel)
    tal = _csv(out / "r9_tallies.csv")
    pick = [t for t in tal if t["line"] == "ac_eval_pick1" and t["key"] == "tau"]
    assert sum(int(t["count"]) for t in pick) == 2 * 3
    fit = _csv(out / "r9_fit.csv")
    assert len(fit) == (2 + 2 + 2) * 2 * 3 + 2 * 3 and all(float(f["fit_seconds"]) > 0 for f in fit)
    md = (out / "summary.md").read_text()
    assert "## Round 9" in md and "### Zebra (per seed)" in md and "without zebra" in md
    assert not (out / "r9_missing.csv").exists()

    # nothing of the earlier tables depends on round 9: the same summary with round 9 hidden is byte-identical
    with monkeypatch.context() as mp:
        mp.setattr(s2, "round9_arms", lambda: ())
        out0 = tmp_path / "out0"
        with contextlib.redirect_stderr(io.StringIO()):
            assert s2.summarize(study, out0, tasks=[ZEB, REG], baselines=["ac", "ac_rf"]) == 0
    for name in ("comparisons.csv", "per_task.csv", "cells.csv", "choices.csv", "splits.csv"):
        assert (out0 / name).read_bytes() == (out / name).read_bytes(), name
    assert md.startswith((out0 / "summary.md").read_text().rstrip("\n"))
    assert not list(out0.glob("r9_*")) and "Round 9" not in (out0 / "summary.md").read_text()

    # an incomplete arm (the timing units of aca_s4 only): reported, exit code 2
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["timing", "--arm", "aca_s4", "--study", study]) == 0
        rc = s2.summarize(study, tmp_path / "out2", tasks=[ZEB, REG], baselines=["ac"])
    assert rc == 2
    miss = _csv(tmp_path / "out2" / "r9_missing.csv")
    assert {m["kind"] for m in miss} == {"aca_s4"} and len(miss) == 2 * 3 - 1
    assert "aca_s4 (priority 3" in (tmp_path / "out2" / "summary.md").read_text()


# --------------------------------------------------------------------------- priority 4 (section 19.7): votes, uniform mixture


def test_priority4_arms_vote_and_uniform_mixture():
    from model.t1 import audit_vote as av
    assert s2.R9_F8 == R9_F8 and s2.round9_arms() == R9 + R9_F8
    for arm in R9_F8:
        a = s2.ARMS[arm]
        k = int(arm.split("_s")[1])
        ref = f"aca_s{k}"
        assert a["family"] == ("nnknn_aa_vote" if arm.startswith("acv") else "nnknn_aa_umix")
        assert a["family"] in av.FAMILIES and a["priority"] == 4 and a["round"] == 9 and a["stage"] == f"s9_{arm}"
        # the vote's cost factor grows with the set count (section 19.7); the uniform mixture costs as nnknn_aa_all_i
        assert a["slow"] == pytest.approx(s2.AUDIT_SLOW * (max(1.0, 0.4 * k) if arm.startswith("acv") else 1.0))
        assert s2.arm_tasks(arm) == SMALL
        # the same 6 grid points and per-task penalties as aca_sK, so the cids are equal; the units differ by stage
        assert s2.r9_grid(arm) == s2.r9_grid(ref)
        for stem in SMALL:
            got = s2.declared(arm, stem)
            assert got == s2.declared(ref, stem)
            for _, p in got:
                aa.check_parameters(a["family"], p, sg.task_type_of(stem), av.family_switches(a["family"]))
        cid = s2.declared(arm, REG)[0][0]
        assert s2.unit_key("st", arm, REG, cid, 50).run_id != s2.unit_key("st", ref, REG, cid, 50).run_id
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"{arm}.json").read_text())
        assert doc["family"] == a["family"] and doc["n_units"] == 18 * 3 * 6 and doc["declaration"].endswith("#19")
        own = [(c["A"], c["B"], c["rule"]) for c in doc["comparisons"] if c["B"].startswith(("aca_", "acu_"))]
        assert own[:2] == [(f"{arm}_pick1", f"{ref}_pick1", 0.98 if arm in ("acv_s8", "acv_s16") else None),
                           (f"{arm}_top5", f"{ref}_top5", None)]   # pick-1 first
        if arm in ("acv_s8", "acv_s16"):
            assert own[2:] == [(f"{arm}_pick1", f"acu_s{k}_pick1", None), (f"{arm}_top5", f"acu_s{k}_top5", None)]
        # jobs: every unit once, one thread on the CPU
        lines = s2.job_lines(arm)
        cover = {}
        for j in lines:
            v = j["argv"]
            assert v[v.index("--arm") + 1] == arm and v[-4:] == ["--device", "cpu", "--threads", "1"]
            lo, hi = map(int, v[v.index("--configs") + 1].split(":"))
            cover.setdefault((v[v.index("--tasks") + 1], v[v.index("--seeds") + 1]), []).extend(range(lo, hi))
        assert set(cover) == {(t, str(s)) for t in SMALL for s in sg.EVAL_SEEDS}
        assert all(sorted(v) == list(range(6)) for v in cover.values())
        assert s2.r9_cost(arm)["cpu_hours"] == pytest.approx(s2.r9_cost(ref)["cpu_hours"] * a["slow"] / s2.AUDIT_SLOW)
        assert all(j["est_seconds"] <= max(s2.CHUNK_SECONDS_R9, s2.r9_unit_seconds(arm, j["argv"][j["argv"].index(
            "--tasks") + 1]) + 1) for j in lines)
    assert s2.R9_AGREE == (("acv_s1", "aca_s1"),)
    # the earlier round-9 files do not list the priority-4 rows
    for arm in R9:
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"{arm}.json").read_text())
        assert not any(c["A"].startswith(("acv", "acu")) or c["B"].startswith(("acv", "acu"))
                       for c in doc["comparisons"])


def test_priority4_end_to_end_agreement_and_rows(fake9, monkeypatch, tmp_path):
    _tiny9(monkeypatch)
    _small(monkeypatch, n=2)
    study = "s9_f8"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("aca_s1", "acv_s1", "aca_s8", "acv_s8", "acu_s8"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", ZEB, REG, "--device", "cpu"]) == 0
        assert tsg.main(["run", "--arm", "be_eval", "--study", study, "--tasks", ZEB, REG, "--device", "cpu"]) == 0
    for arm, fam in (("acv_s8", "nnknn_aa_vote"), ("acu_s8", "nnknn_aa_umix")):
        cid, p = s2.declared(arm, ZEB)[0]
        u = tracking.load_unit(s2.unit_key(study, arm, ZEB, cid, 50), config=None)
        assert u.config["family"] == fam and u.config["stage"] == f"s9_{arm}" and u.config["parameters"] == p
    readers = dict(s2.READERS, ac=_fake_reader(), ac_rf=_fake_reader(offset=0.1))
    monkeypatch.setattr(s2, "READERS", readers)
    out = tmp_path / "out"
    with contextlib.redirect_stderr(io.StringIO()):
        s2.summarize(study, out, tasks=[ZEB, REG], baselines=["ac", "ac_rf"])
    got = {(c["A"], c["B"], c["scope"]): c for c in _csv(out / "r9_comparisons.csv")}
    assert got[("acv_s8_pick1", "aca_s8_pick1", "all")]["tasks"] == "2"
    assert got[("acv_s8_pick1", "aca_s8_pick1", "all")]["rule"] == "pick-1 GMR below 0.98"
    assert got[("acv_s8_pick1", "acu_s8_pick1", "all")]["tasks"] == "2"
    assert got[("acu_s8_pick1", "aca_s8_pick1", "all")]["tasks"] == "2"
    assert got[("acv_s1_pick1", "aca_s1_pick1", "all")]["rule"] == "reference"
    assert got[("acv_s16_pick1", "aca_s16_pick1", "all")]["tasks"] == "0"   # absent arms: absent rows
    agree = _csv(out / "r9_agree.csv")
    assert len(agree) == 2 * 3 * 2 and {(r["A"], r["B"]) for r in agree} == {("acv_s1", "aca_s1")}
    for r in agree:
        assert r["cid_A"] == r["cid_B"] and float(r["fit_seconds_A"]) > 0 and float(r["fit_seconds_B"]) > 0
        assert float(r["max_abs_diff"]) < 1e-2   # one set: the same model up to float rounding (2 epochs here)
        if r["task"] == ZEB:
            assert float(r["agreement"]) == 1.0
    md = (out / "summary.md").read_text()
    assert "acv_s1 vs aca_s1" in md and "r9_agree.csv" in md
    assert "| acv_s8 |" in md and "| acu_s8 |" in md   # fit seconds per arm
    fit = _csv(out / "r9_fit.csv")
    assert {f["arm"] for f in fit} == {"aca_s1", "acv_s1", "aca_s8", "acv_s8", "acu_s8"}


# --------------------------------------------------------------------------- review fixes of 2026-12-16


def test_vote_slow_factor_values():
    assert [round(s2.vote_slow(k), 2) for k in (1, 8, 16)] == [1.6, 5.12, 10.24]
    assert [s2.ARMS[f"acv_s{k}"]["slow"] for k in (1, 8, 16)] == [s2.vote_slow(k) for k in (1, 8, 16)]
    # the factor is an estimate only: not in the declared file (whose cids equal aca_sK's)
    for k in (1, 8, 16):
        assert "slow" not in json.loads((tsg.PACK / s2.STAGE2_DIR / f"acv_s{k}.json").read_text())


def test_non_finite_text_matches_whole_words_only():
    for msg in ("Function 'MulBackward0' returned nan values in its 0th output.", "loss is inf",
                "Input contains NaN, infinity or a value too large", "non-finite loss", "Nonfinite adapter loss",
                "prediction is not finite", "got -inf"):
        assert s2.non_finite_text(msg), msg
    for msg in ("error during inference", "missing information", "index out of range", "infer the shape",
                "must be finite and positive", "nanosecond timer"):
        assert not s2.non_finite_text(msg), msg


def _cells(lines, tasks, err=0.2, seeds=(50, 51, 52)):
    return {(ln, t): {s: dict(test_error=err if ln.startswith("x") else 0.25, n=100, wrong=None) for s in seeds}
            for ln in lines for t in tasks}


def test_rule_verdict_needs_full_coverage_and_scope_all():
    tasks = [f"regression__t{i}" for i in range(4)]
    full = _cells(("x_pick1", "y_pick1"), tasks)
    r = s2.r9_comparison(full, "x_pick1", "y_pick1", tasks, "all", sg.EVAL_SEEDS, 0.98, "t", declared=4)
    assert r["tasks"] == 4 and r["finite_tasks"] == 4 and r["verdict"] == "below 0.98"
    # a task short of the declared count: incomplete
    part = _cells(("x_pick1", "y_pick1"), tasks[:3])
    r = s2.r9_comparison(part, "x_pick1", "y_pick1", tasks, "all", sg.EVAL_SEEDS, 0.98, "t", declared=4)
    assert r["tasks"] == 3 and r["verdict"] == "incomplete"
    # a non-finite log-ratio on one task: incomplete
    inf = _cells(("x_pick1", "y_pick1"), tasks)
    for s in sg.EVAL_SEEDS:
        inf[("x_pick1", tasks[0])][s] = dict(test_error=float("inf"), n=100, wrong=None)
    r = s2.r9_comparison(inf, "x_pick1", "y_pick1", tasks, "all", sg.EVAL_SEEDS, 0.98, "t", declared=4)
    assert r["finite_tasks"] == 3 and r["verdict"] == "incomplete"
    # other scopes (per seed, without zebra, ...) never carry a verdict
    r = s2.r9_comparison(full, "x_pick1", "y_pick1", tasks, "seed 50", (50,), 0.98, "t")
    assert r["verdict"] == "-" and r["rule"].endswith("(read on scope all only)")
    # no rule: a reference row, as before
    r = s2.r9_comparison(full, "x_pick1", "y_pick1", tasks, "all", sg.EVAL_SEEDS, None, "t", declared=4)
    assert r["verdict"] == "-" and r["rule"] == "reference"


def test_set_count_rows_are_listed_pick1_first():
    for k in (1, 8, 16, 32):
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"aca_s{k}.json").read_text())
        own = [(c["A"], c["B"], c["rule"]) for c in doc["comparisons"] if c["B"].startswith("aca_s4")]
        assert own == [(f"aca_s{k}_pick1", "aca_s4_pick1", 0.98), (f"aca_s{k}_top5", "aca_s4_top5", None)]
