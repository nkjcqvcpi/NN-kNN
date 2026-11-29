import copy

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from model.common import tracking
from model.common.core import make_optimizer
from model.t1 import records
from model.t1.soft_forest import SoftForest, PairForestAdapter, pair_gate_scales, online_terms, predict_cached
from model.t1.soft_forest_training import train_soft_forest, predict_online
from model.t1.forest_alternating import extract_context, task_loss
from model.t1.pairwise_adaptation import pair_features, predict_pairs
from model.t1.alternative_adaptation import retrieved_pairs
from test_t1_training_schemes import fixture


def source_forest(kind="regression", *, stump=False):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(55, 3)).astype(np.float32)
    y = (x[:, 0] > .1).astype(int) if kind == "classification" else x[:, 0] + .4*x[:, 1]**2
    constructor = RandomForestClassifier if kind == "classification" else RandomForestRegressor
    forest = constructor(n_estimators=4, max_depth=4, min_samples_leaf=55 if stump else 3, random_state=7).fit(x, y)
    return forest, x


@pytest.mark.parametrize("kind", ("regression", "classification"))
@pytest.mark.parametrize("stump", (False, True))
def test_import_fidelity_mass_irregular_shapes_and_checkpoint(kind, stump):
    rf, x = source_forest(kind, stump=stump)
    soft = SoftForest.from_sklearn(rf, temperature=.2)
    tx = torch.from_numpy(x)
    expected = rf.predict_proba(x) if kind == "classification" else rf.predict(x)[:, None]
    np.testing.assert_allclose(soft.imported_hard(tx).numpy(), expected, atol=1e-14, rtol=1e-14)
    output, probabilities = soft(tx, return_leaf_probabilities=True)
    tree_ids = soft.tree_index[soft.leaf_nodes]
    assert (probabilities >= 0).all()
    for tree in range(len(rf.estimators_)):
        torch.testing.assert_close(probabilities[:, tree_ids == tree].sum(1), torch.ones(len(x)))
    if kind == "classification":
        assert (output > 0).all()
        torch.testing.assert_close(output.sum(1), torch.ones(len(x)))
    torch.testing.assert_close(soft(tx[:12].reshape(3, 4, 3)), output[:12].reshape(3, 4, -1))
    restored = SoftForest.from_checkpoint(soft.checkpoint())
    torch.testing.assert_close(restored(tx), output, rtol=0, atol=0)
    with torch.no_grad():
        soft.thresholds.add_(.17)
        soft.leaf_values.add_(torch.linspace(-.04,.05,soft.leaf_values.numel()).reshape_as(soft.leaf_values))
        soft.temperature.mul_(.75)
    restored = SoftForest.from_checkpoint(soft.checkpoint())
    torch.testing.assert_close(restored(tx),soft(tx),rtol=0,atol=0)
    np.testing.assert_allclose(restored.imported_hard(tx).numpy(),expected,atol=1e-14,rtol=1e-14)
    assert soft.size_info()["nodes"] == sum(t.tree_.node_count for t in rf.estimators_)
    with pytest.raises(ValueError, match="finite"):
        soft(torch.full((1, 3), float("nan")))


def test_exact_sklearn_dtype_boundary_and_class_order():
    rf, x = source_forest()
    soft = SoftForest.from_sklearn(rf)
    values = []
    for tree in rf.estimators_:
        for feature, threshold in zip(tree.tree_.feature, tree.tree_.threshold):
            if feature < 0:
                continue
            for value in (threshold, np.nextafter(np.float32(threshold), np.float32(-np.inf)),
                          np.nextafter(np.float32(threshold), np.float32(np.inf))):
                row = x[0].astype(np.float64).copy()
                row[feature] = value
                values.append(row)
    values = np.array(values)
    np.testing.assert_allclose(soft.imported_hard(torch.tensor(values)).numpy()[:, 0], rf.predict(values), rtol=1e-14, atol=1e-14)
    y = np.where(x[:, 0] > .1, 7, 2)
    clf = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=2).fit(x, y)
    imported = SoftForest.from_sklearn(clf)
    np.testing.assert_array_equal(imported.classes.numpy(), clf.classes_)
    np.testing.assert_allclose(imported.imported_hard(torch.from_numpy(x)).numpy(), clf.predict_proba(x))


def test_threshold_leaf_and_input_finite_differences():
    topology = dict(task_type="regression", n_features=2, roots=[0], left=[1,-1,-1],
        right=[2,-1,-1], feature=[0,-2,-2], threshold=[.1,-2,-2],
        values=[[0.],[-.4],[.8]], tree_index=[0,0,0], classes=np.empty(0,dtype=np.int64))
    forest = SoftForest(topology, temperature=.7, feature_scales=[1.3,.5], dtype=torch.float64)
    x = torch.tensor([[-.3,.2],[.8,-.1]], dtype=torch.float64, requires_grad=True)
    from torch.func import functional_call
    def fn(inputs, thresholds, leaves):
        return functional_call(forest, {"thresholds":thresholds,"leaf_values":leaves}, (inputs,))
    assert torch.autograd.gradcheck(fn, (x, forest.thresholds, forest.leaf_values), eps=1e-6, atol=1e-6, rtol=1e-5)
    gx, gt, gl = torch.autograd.grad(forest(x).sum(), (x, forest.thresholds, forest.leaf_values))
    assert gx[:,0].abs().sum() > 0 and torch.equal(gx[:,1], torch.zeros(2,dtype=torch.float64))
    assert gt.abs().sum() > 0 and (gl > 0).all()


def pair_fixture(kind="regression"):
    model, cc, data, _ = fixture(kind)
    context = extract_context(model, data, splits=("train", "val", "test"))
    pairs = retrieved_pairs(context)
    a,b,y = (pairs[k] for k in ("a","b","target"))
    x = np.concatenate((pair_features(a,b), pair_features(b,a)))
    target = np.concatenate((y,y if kind == "classification" else -y)).reshape(-1)
    constructor = RandomForestClassifier if kind == "classification" else RandomForestRegressor
    rf = constructor(n_estimators=3, max_depth=3, min_samples_leaf=1, random_state=5).fit(x,target)
    forest = SoftForest.from_sklearn(rf, temperature=.3, feature_scales=pair_gate_scales(context))
    return model, cc, data, context, rf, PairForestAdapter(forest, context)


@pytest.mark.parametrize("kind", ("classification", "regression"))
def test_pair_semantics_online_parity_self_exclusion_and_feature_gradients(kind):
    model, cc, data, context, rf, adapter = pair_fixture(kind)
    hard = predict_cached(adapter, context, context["val"], hard=True)
    np.testing.assert_allclose(hard, predict_pairs(rf, context, context["val"], family="pair_trees"), rtol=1e-7, atol=1e-8)
    online = predict_online(model, adapter, data.X_val)
    np.testing.assert_allclose(online["final"], predict_cached(adapter, context, context["val"]), rtol=1e-6, atol=1e-7)
    changed = copy.deepcopy(context)
    changed["val"]["target"][:] = 999
    changed["test"]["target"][:] = -999
    np.testing.assert_array_equal(pair_gate_scales(context), pair_gate_scales(changed))
    np.testing.assert_array_equal(online["final"], predict_cached(adapter, changed, changed["val"]))
    a,b = torch.from_numpy(context["case_z"][:3]), torch.from_numpy(context["case_z"][3:])
    torch.testing.assert_close(adapter.pair_values(a,b), adapter.pair_values(b,a) * (1 if kind=="classification" else -1))
    if kind == "regression":
        torch.testing.assert_close(adapter.pair_values(a,a), torch.zeros(3), rtol=0, atol=0)
    model.train()
    terms = online_terms(model, adapter, data.X_train, query_case_ids=torch.arange(len(data.X_train)))
    assert not (((terms["indices"] == torch.arange(len(data.X_train))[:,None]) & (terms["weights"] > 0)).any())
    task_loss(terms["feature_path"], data.y_train, kind).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.feature_extractor.parameters())
    assert model.biases.grad is None  # weights/p0 detached in this isolated probe
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("joint", (False, True))
def test_epoch_resume_exact_and_selected_optimizer_state(joint, tmp_path, monkeypatch):
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path))
    model, cc, data, context, _, adapter = pair_fixture()
    initial_core, initial_adapter = copy.deepcopy(model.state_dict()), copy.deepcopy(adapter.state_dict())
    settings = dict(epochs=3,patience=4,batch_size=4,microbatch_size=2,adapter_lr=.003,grad_clip=5.)
    def fit(run):
        model.load_state_dict(initial_core)
        model._invalidate_case_cache()
        adapter.load_state_dict(initial_adapter)
        info = train_soft_forest(adapter, context, settings, seed=5, run=run,
            **(dict(model=model,data=data,core_config=cc,core_optimizer=make_optimizer(model,cc),locality_weight=.1) if joint else {}))
        return copy.deepcopy(model.state_dict()),copy.deepcopy(adapter.state_dict()),info
    with tracking.open_run(records.key("sf","full"),config={}) as run:
        expected_core,expected_adapter,info = fit(run)
    key = records.key("sf","resume")
    with pytest.raises(RuntimeError, match="interrupted"):
        with tracking.open_run(key,config={}) as run:
            save=run.save_resume
            def stop(*args,**kwargs):
                save(*args,**kwargs)
                if kwargs["step"]==1:
                    raise RuntimeError("interrupted")
            monkeypatch.setattr(run,"save_resume",stop)
            fit(run)
    with tracking.open_run(key,config={}) as run:
        actual_core,actual_adapter,resumed=fit(run)
    assert info["history"]==resumed["history"] and info["selected_epoch"]==resumed["selected_epoch"]
    for k in actual_core:
        torch.testing.assert_close(expected_core[k],actual_core[k],rtol=0,atol=0)
        if not joint:
            torch.testing.assert_close(initial_core[k],actual_core[k],rtol=0,atol=0)
    for k in actual_adapter:
        torch.testing.assert_close(expected_adapter[k],actual_adapter[k],rtol=0,atol=0)
    for k,state in info["optimizer"]["state"].items():
        for name in state:
            torch.testing.assert_close(state[name],resumed["optimizer"]["state"][k][name],rtol=0,atol=0)


def test_recorded_driver_selection_and_no_recomputation(tmp_path, monkeypatch):
    from tools import t1_soft_forest as driver
    from test_t1_forest_alternating import setup
    model,cc,data,context,rf,core,ctx,source=setup("regression","local_pair_random_forest",tmp_path,monkeypatch)
    monkeypatch.setitem(driver.SETTINGS,"epochs",2)
    monkeypatch.setitem(driver.SETTINGS,"batch_size",4)
    monkeypatch.setitem(driver.SETTINGS,"microbatch_size",2)
    imported=driver.run_import("sf","regression__toy",7,source,ctx,context)
    reg=dict(locality_weight=.1,near_scale=1.,retrieval_weight=1.)
    real_train=driver.train_soft_forest
    def guarded_train(adapter,training_context,*args,**kwargs):
        assert "test" not in training_context
        return real_train(adapter,training_context,*args,**kwargs)
    monkeypatch.setattr(driver,"train_soft_forest",guarded_train)
    warm=[driver.run_candidate("sf","regression__toy",7,cid,imported,core,imported,context,reg,lambda:data) for cid in driver.TEMPERATURES]
    selected=driver.choose_warm(warm)
    continuations=[driver.run_candidate("sf","regression__toy",7,cid,imported,core,selected,context,reg,lambda:data) for cid in ("f","j")]
    evaluations=[]
    for method,units,chosen in (("soft_forest_frozen",warm,selected),
            ("soft_forest_frozen_continued",[continuations[0]],continuations[0]),
            ("soft_forest_joint",[continuations[1]],continuations[1])):
        evaluated=driver.evaluate_selected("sf","regression__toy",7,method,units,chosen,context,lambda:data)
        row=records.record(evaluated,"row")
        assert row["test_n"]==len(data.y_test)
        if method != "soft_forest_joint":
            assert row["initial_core_hash"]==row["selected_core_hash"]
        evaluations.append((method,units,chosen))
    assert all(not any(k.startswith("test_") for k in records.record(u,"row")) for u in [*warm,*continuations])
    def forbidden(*args,**kwargs):
        raise AssertionError("completed unit recomputed")
    monkeypatch.setattr(driver,"train_soft_forest",forbidden)
    monkeypatch.setattr(driver,"predict_cached",forbidden)
    monkeypatch.setattr(driver,"predict_online",forbidden)
    monkeypatch.setattr(driver.records,"unpack",forbidden)
    driver.run_import("sf","regression__toy",7,source,ctx,context)
    for cid in driver.TEMPERATURES:
        driver.run_candidate("sf","regression__toy",7,cid,imported,core,imported,context,reg,forbidden)
    for cid in ("f","j"):
        driver.run_candidate("sf","regression__toy",7,cid,imported,core,selected,context,reg,forbidden)
    for method,units,chosen in evaluations:
        driver.evaluate_selected("sf","regression__toy",7,method,units,chosen,context,forbidden)
    monkeypatch.setitem(driver.SETTINGS,"adapter_lr",.004)
    with pytest.raises(tracking.ConfigMismatchError):
        driver.run_candidate("sf","regression__toy",7,"w0",imported,core,imported,context,reg,forbidden)


def test_temperature_selection_ignores_test_and_ties_keep_candidate_order(monkeypatch):
    from tools import t1_soft_forest as driver
    rows=[dict(candidate="w1",val_task_loss=.2,val_error=.3,test_error=0.),
          dict(candidate="w0",val_task_loss=.2,val_error=.3,test_error=999.)]
    monkeypatch.setattr(driver.records,"record",lambda row,name:row)
    assert driver.choose_warm(rows)["candidate"]=="w0"
    rows[0]["val_task_loss"] = .1
    assert driver.choose_warm(rows)["candidate"]=="w1"


def test_isolated_paths_add_to_full_loss_gradient_and_raw_has_no_feature_path():
    from dataclasses import replace
    from model.common.core import build_model
    for raw in (False,True):
        model,cc,data,context,rf,adapter=pair_fixture()
        if raw:
            model=build_model(data.X_train,data.y_train,replace(cc,representation="raw"),None)
            context=extract_context(model,data)
            pairs=retrieved_pairs(context)
            a,b,y=(pairs[k] for k in ("a","b","target"))
            rf=RandomForestRegressor(n_estimators=3,max_depth=3,random_state=5).fit(
                np.concatenate((pair_features(a,b),pair_features(b,a))),np.concatenate((y,-y)).reshape(-1))
            adapter=PairForestAdapter(SoftForest.from_sklearn(rf,temperature=.3,feature_scales=pair_gate_scales(context)),context)
        model.train()
        terms=online_terms(model,adapter,data.X_train,query_case_ids=torch.arange(len(data.X_train)))
        parameters=[p for p in model.parameters() if p.requires_grad]
        def gradients(key):
            values=torch.autograd.grad(task_loss(terms[key],data.y_train,"regression"),parameters,retain_graph=True,allow_unused=True)
            return [torch.zeros_like(p) if g is None else g for p,g in zip(parameters,values)]
        full,feature,direct=(gradients(k) for k in ("final","feature_path","direct_path"))
        for expected,a,b in zip(full,feature,direct):
            torch.testing.assert_close(expected,a+b,atol=1e-7,rtol=1e-5)
        if raw:
            assert all(torch.count_nonzero(g)==0 for g in feature)
            assert any(torch.count_nonzero(g)>0 for g in direct)
        else:
            assert any(torch.count_nonzero(g)>0 for g in feature)


def test_zero_core_learning_rate_matches_frozen_adapter_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("NNKNN_RUNS",str(tmp_path))
    model,cc,data,context,_,adapter=pair_fixture()
    initial=copy.deepcopy(adapter.state_dict())
    settings=dict(epochs=2,patience=4,batch_size=4,microbatch_size=2,adapter_lr=.003,grad_clip=5.)
    with tracking.open_run(records.key("sf","frozen"),config={}) as run:
        frozen=train_soft_forest(adapter,context,settings,seed=8,run=run)
    expected=copy.deepcopy(adapter.state_dict())
    adapter.load_state_dict(initial)
    optimizer=make_optimizer(model,cc)
    for group in optimizer.param_groups:
        group["lr"]=0.
    with tracking.open_run(records.key("sf","joint0"),config={}) as run:
        joint=train_soft_forest(adapter,context,settings,seed=8,run=run,model=model,data=data,
            core_config=cc,core_optimizer=optimizer,locality_weight=.1)
    assert frozen["selected_epoch"]==joint["selected_epoch"]
    for name,value in expected.items():
        torch.testing.assert_close(value,adapter.state_dict()[name],atol=2e-6,rtol=1e-5)
    np.testing.assert_allclose([r["train_final_loss"] for r in frozen["history"]],
        [r["train_final_loss"] for r in joint["history"]],atol=1e-7,rtol=1e-5)
