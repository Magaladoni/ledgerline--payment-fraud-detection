import ast
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
from src import batch,engine,fixtures,monitor
from src.config import DEFAULTS,ROOT
from src.features import INPUTS,engineer,validate
from src.drift import psi
from scripts.import_bundle import install


def test_leakage_allowlist_and_dtype():
    frame=fixtures.transactions(9)
    before=engineer(frame)
    np.testing.assert_array_equal(before,engineer(frame.assign(isFraud=0,newbalanceOrig=-100,nameOrig="leak",isFlaggedFraud=1)))
    assert list(before.filter(like="type_").sum(axis=1))==[1]*9
    assert set(before.dtypes)=={np.dtype("float32")}
    assert set(INPUTS)=={"step","type","amount","oldbalanceOrg","oldbalanceDest"}


@pytest.mark.parametrize("field,value",[("step",0),("step",1.4),("step",np.inf),("type","UNKNOWN"),("amount",np.nan),
                                         ("amount",-2),("oldbalanceOrg",1e15),("oldbalanceDest","missing")])
def test_invalid(field,value):
    df=fixtures.transactions(1).assign(**{field:value})
    with pytest.raises(ValueError):
        engine.predict(df,"fixture","fixture",.6,.4,.8)


def test_missing_and_thresholds():
    with pytest.raises(ValueError,match="Missing columns"):
        validate(pd.DataFrame({"amount":[1]}))
    with pytest.raises(ValueError,match="Thresholds"):
        engine.predict(fixtures.transactions(1),"fixture","fixture",1.3,.4,.8)


def test_scoring_and_explanation():
    df=fixtures.transactions(10)
    out,ms=engine.predict(df,"fixture","fixture",.65,.35,.8)
    assert ms>0 and out.score.between(0,1).all()
    for i in range(len(df)):
        terms,base,_=engine.explain(df.iloc[i:i+1],"fixture","fixture")
        assert 1/(1+np.exp(-(base+terms.sum())))==pytest.approx(out.iloc[i].score)
    assert len(engine.predict(df,"fixture","fixture",0,.35,.8)[0].query("action=='Flag'"))==len(df)


def test_batch_chunking_validation_csv():
    df=fixtures.transactions(570)
    df.loc[257,"amount"]=-5
    raw=df.to_csv(index=False).encode()
    out=batch.score_csv(raw,"fixture",DEFAULTS)
    assert len(out)==570 and out.row.tolist()==list(range(1,571))
    assert out.error.ne("").sum()==1 and pd.isna(out.loc[257,"score"])
    assert pd.read_csv(io.BytesIO(batch.export_csv(out))).shape==out.shape
    assert "'=1+1" in batch.export_csv(pd.DataFrame({"x":["=1+1"]})).decode("utf-8-sig")
    for invalid in [b"",b"a,b\n1,2",b"step,type,amount,oldbalanceOrg,oldbalanceDest\n",b"x"*(8*1024*1024+1)]:
        with pytest.raises(ValueError):
            batch.score_csv(invalid,"fixture",DEFAULTS)


def test_investigation_atomicity_and_seed(ledger):
    db=ledger
    before=db.query("SELECT COUNT(*) n FROM transactions").iloc[0,0]
    db.seed("fixture")
    assert db.query("SELECT COUNT(*) n FROM transactions").iloc[0,0]==before
    result,_=engine.predict(fixtures.transactions(1),"fixture","fixture",0,.35,.8)
    tx=db.store(result,"fixture","fixture",0,"Manual input")[0]
    assert db.query("SELECT status FROM alerts WHERE tx_id=?",[tx]).iloc[0,0]=="Open"
    db.review(tx,0,"Investigating",None,"Verify ledger")
    db.review(tx,1,"Closed",0,"Authorized by customer")
    with pytest.raises(ValueError,match="changed"):
        db.review(tx,0,"Flagged",1,"Stale")
    assert db.query("SELECT outcome FROM transactions WHERE id=?",[tx]).iloc[0,0]==0
    assert db.query("SELECT status FROM alerts WHERE tx_id=?",[tx]).iloc[0,0]=="Closed"
    assert len(db.query("SELECT * FROM notes WHERE tx_id=?",[tx]))==2
    db.save_settings("fixture",{**DEFAULTS,"threshold":.8})
    assert db.settings("fixture")["threshold"]==.8
    sql,args=db.where("fixture",kinds=[])
    assert db.query("SELECT * FROM transactions"+sql,args).empty


def test_transaction_rollback(ledger):
    import sqlite3
    res,_=engine.predict(fixtures.transactions(2),"fixture","fixture",0,.35,.8)
    res.loc[1,"score"]=2.
    with pytest.raises(sqlite3.IntegrityError):
        ledger.store(res,"fixture","fixture",0,"rollback")
    assert ledger.query("SELECT * FROM transactions WHERE source='rollback'").empty


def test_psi_and_telemetry():
    r=pd.Series(np.arange(100))
    assert psi(r,r)==0 and psi(r,r+500)>.25 and psi(r[:5],r) is None
    c=pd.Series(["TRANSFER"]*80+["PAYMENT"]*20)
    assert psi(c,c,True)==0
    from time import perf_counter
    monitor.record("test",perf_counter(),2)
    _,samples,total,_=monitor.sample()
    assert 0<=samples[-1]["ram"]<=100 and samples[-1]["process_mb"]>0 and total["test"]>=2


def test_notebook_contract_and_no_local_training():
    nb=json.loads((ROOT/"notebooks/PaySim_Cloud_Training.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            source="".join(cell["source"])
            ast.parse(source.split("\n",1)[1] if source.startswith("%%writefile") else source)
            if 'Path("features.py").write_text(' in source:
                code=ast.parse(source).body[-1].value.args[0].value
                assert code==(ROOT/"src/features.py").read_text(encoding="utf-8").rstrip()+"\n"
    for name in ["src","views","scripts"]:
        for p in (ROOT/name).glob("*.py"):
            tree=ast.parse(p.read_text(encoding="utf-8"))
            assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in {"fit","fit_transform"} for n in ast.walk(tree))


def test_artifact_rejection(tmp_path):
    target=tmp_path/"bad.zip"
    with zipfile.ZipFile(target,"w") as z:
        z.writestr("unlisted.txt","unexpected")
    with pytest.raises(ValueError,match="Unexpected archive"):
        install(target,tmp_path/"models")
    assert not (tmp_path/"models/active.json").exists()


def test_real_serialized_logistic_inference_without_fitting(tmp_path):
    """Manually specified coefficients exercise sklearn execution and joblib portability plumbing."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    df=engineer(fixtures.transactions(3))
    p=df.shape[1]
    scaler=StandardScaler()
    scaler.mean_,scaler.scale_,scaler.var_=np.zeros(p),np.ones(p),np.ones(p)
    scaler.n_features_in_,scaler.feature_names_in_=p,df.columns.to_numpy()
    model=LogisticRegression()
    model.classes_,model.coef_,model.intercept_,model.n_features_in_=np.array([0,1]),np.ones((1,p))*.02,np.array([-1.]),p
    joblib.dump(scaler,tmp_path/"logistic-prep.joblib")
    joblib.dump(model,tmp_path/"logistic.joblib")
    prep,loaded=engine.load_pair(tmp_path,"logistic")
    np.testing.assert_allclose(loaded.predict_proba(prep.transform(df))[:,1],1/(1+np.exp(1-df.sum(axis=1)*.02)),rtol=1e-5)

