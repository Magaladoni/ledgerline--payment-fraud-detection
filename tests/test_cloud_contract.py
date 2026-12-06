"""Exercise export consumers with test-only data. Nothing is fitted or activated in the app."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT
from src.features import INPUTS,engineer
from src import fixtures
from scripts import import_bundle as imp


def test_cloud_metric_and_threshold_formulas():
    from sklearn import metrics
    nb=json.loads((ROOT/"notebooks/PaySim_Cloud_Training.ipynb").read_text(encoding="utf-8"))
    source=next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("%%writefile train.py"))
    definitions=[n for n in ast.parse(source.split("\n",1)[1]).body if isinstance(n,ast.FunctionDef) and n.name in {"assess","chosen_threshold"}]
    env={**vars(metrics),"np":np}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),"<cloud metrics>","exec"),env)
    y=np.array([0,0,1,1])
    p=np.array([.01,.70,.65,.95])
    assert env["chosen_threshold"](y,p)==pytest.approx(.65)
    result=env["assess"](y,p,.68,np.array([20,10,200,100]))
    assert result["matrix"]==[[1,1],[1,1]] and result["missed_value"]==200
    assert result["review_cost"]==10 and result["specificity"]==.5


def test_balance_free_cloud_policy_matches_importer():
    """Construct the unfitted cloud transformer and inspect its allowlist without fitting."""
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_selection import SelectPercentile, f_classif
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    nb=json.loads((ROOT/"notebooks/PaySim_Cloud_Training.ipynb").read_text(encoding="utf-8"))
    source=next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("%%writefile train.py"))
    nodes=ast.parse(source.split("\n",1)[1]).body
    keep=[n for n in nodes if (isinstance(n,ast.FunctionDef) and n.name=="preprocessing") or
          (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="CLEAN_FEATURES")]
    env=dict(Pipeline=Pipeline,ColumnTransformer=ColumnTransformer,SelectPercentile=SelectPercentile,
             f_classif=f_classif,StandardScaler=StandardScaler)
    exec(compile(ast.Module(body=keep,type_ignores=[]),"<cloud input policy>","exec"),env)
    names=env["CLEAN_FEATURES"]
    assert names==imp.CLEAN_FEATURES
    frame=fixtures.transactions(15)
    pd.testing.assert_frame_equal(engineer(frame)[names],engineer(frame.assign(oldbalanceOrg=1e10,oldbalanceDest=0))[names])
    prep=env["preprocessing"](names)
    # An explicit fitted-selector test double exercises import policy checks without training.
    prep["selection"].get_support=lambda: np.ones(len(names),dtype=bool)
    manifest=dict(feature_policy="paysim_no_balances",scoring_inputs=["step","type","amount"],allowed_features=names)
    imp.verify_feature_policy(manifest,prep,dict(selected_features=names))
    prep["allowed"].remainder="passthrough"
    with pytest.raises(ValueError,match="allowlist"):
        imp.verify_feature_policy(manifest,prep,dict(selected_features=names))


def test_atomic_activation_and_parity_failure(tmp_path,monkeypatch):
    import importlib.metadata as meta
    root=tmp_path/"models"
    ref=fixtures.transactions(6)
    scores=np.linspace(.1,.6,len(ref))
    for n in imp.NAMES:
        ref["score_"+n]=scores
    members={n:b"installer test double" for n in imp.FILES}
    members["reference.csv"]=ref.to_csv(index=False).encode()
    members["evaluation.json"]=json.dumps({n:{"threshold":.5} for n in imp.NAMES}).encode()
    feature=(ROOT/"src/features.py").read_text(encoding="utf-8").rstrip()+"\n"
    m=dict(version="a"*32,inputs=INPUTS,features=engineer(ref).columns.tolist(),schema=1,best="logistic",
           python="3.12",versions={k:meta.version(k) for k in ("numpy","pandas","scikit-learn","scipy","joblib","xgboost-cpu")},
           feature_sha256=hashlib.sha256(feature.encode()).hexdigest(),
           files={n:hashlib.sha256(v).hexdigest() for n,v in members.items()})
    archive=tmp_path/"contract.zip"

    class Passthrough:
        def transform(self,x):
            return x

    class KnownScores:
        def predict_proba(self,x):
            return np.column_stack([1-scores,scores])

    def write():
        with zipfile.ZipFile(archive,"w") as z:
            for n,v in members.items():
                z.writestr(n,v)
            z.writestr("manifest.json",json.dumps(m))

    write()
    monkeypatch.setattr(imp,"load_pair",lambda *_:(Passthrough(),KnownScores()))
    assert imp.install(archive,root)==m["version"]
    pointer=(root/"active.json").read_bytes()
    assert imp.install(archive,root)==m["version"]
    m["version"]="b"*32
    write()
    scores[:]=0
    with pytest.raises(ValueError,match="score mismatch"):
        imp.install(archive,root)
    assert (root/"active.json").read_bytes()==pointer
    assert not (root/m["version"]).exists()


def test_advanced_views_with_report_double(ledger,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src import engine
    from src import database as db
    version="test-only-report"
    monkeypatch.setattr(engine,"active",lambda:version)
    counts={"matrix":[[7,1],[1,1]],"accuracy":.8,"precision":.5,"recall":.5,"f1":.5,"specificity":.875,"fpr":.125,"missed_value":30.,"review_cost":10.}
    report={n:dict(test=counts,validation=counts,train_accuracy=.8,val_ap=.5,roc_auc=.5,pr_auc=.5,ap=.5,training_s=1.,
        latency_ms=1.,size_bytes=1024,curves={"roc":[[0,1],[0,1]],"pr":[[1,0],[.2,1]]},threshold=.5,
        sweep=[counts for _ in range(101)],importance={"log_amount":.2}) for n in imp.NAMES}
    monkeypatch.setattr(engine,"metadata",lambda v:({"best":"logistic"},report))
    app=AppTest.from_string("from views.intelligence import model_lab\nmodel_lab()").run(timeout=45)
    assert not app.exception
    assert not app.slider
    app.checkbox[0].check().run()
    app.slider[0].set_value(19).run()
    assert not app.exception and len(app.get("plotly_chart"))>=4

