"""Offline checks for the hosted acquisition flow and installed production-candidate artifacts."""
import json
import sqlite3
import sys
import types
import zipfile
from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scripts import audit_bundle, import_bundle
from src import batch, database as db, engine, fixtures
from src.config import MODELS, ROOT


def test_kagglehub_handoff(tmp_path,monkeypatch):
    """Exercise real notebook cell order with an offline provider and a tiny synthetic CSV."""
    notebook=json.loads((ROOT/"notebooks/PaySim_Cloud_Training.ipynb").read_text(encoding="utf-8"))
    sources=["".join(cell["source"]) for cell in notebook["cells"]]
    prep=next(s for s in sources if s.startswith("%%writefile prepare.py"))
    acquire=next(s for s in sources if s.startswith("import kagglehub"))
    assert sources.index(prep)<sources.index(acquire)<next(i for i,s in enumerate(sources) if s.startswith('subprocess.run([python,"train.py"'))
    assert "dataset_download" not in prep and "urlretrieve" not in prep
    assert any("kagglehub==" in s for s in sources[:sources.index(acquire)])
    nested=tmp_path/"provider"/"version-2"
    nested.mkdir(parents=True)
    fixture=fixtures.transactions(400).assign(nameOrig="C1",nameDest="C2")
    csv=nested/"PS_fixture.csv"
    fixture.to_csv(csv,index=False)
    download=Mock(return_value=str(tmp_path/"provider"))
    monkeypatch.setitem(sys.modules,"kagglehub",types.SimpleNamespace(dataset_download=download))
    monkeypatch.setitem(sys.modules,"features",sys.modules["src.features"])
    monkeypatch.chdir(tmp_path)
    def run(args,check):
        assert download.call_count==1 and args==[sys.executable,"prepare.py",str(csv)] and check
        monkeypatch.setattr(sys,"argv",args[1:])
        exec(compile(prep.split("\n",1)[1],"prepare.py","exec"),{"__name__":"__main__"})
    from pathlib import Path
    env=dict(on_colab=True,on_kaggle=False,Path=Path,python=sys.executable,subprocess=types.SimpleNamespace(run=run))
    exec(acquire,env)
    download.assert_called_once_with("ealaxi/paysim1")
    assert json.loads((tmp_path/"bundle/inspection.json").read_text())["source_rows"]==400
    csv.rename(nested/"unrelated.csv")
    with pytest.raises(ValueError,match="found 0"):
        exec(acquire,env)


def test_ledger_migration_preserves_investigations(tmp_path,monkeypatch):
    monkeypatch.setattr(db,"DB",tmp_path/"old.sqlite3")
    old=(ROOT/"src/schema.sql").read_text().replace("oldbalanceOrg REAL, oldbalanceDest REAL,",
                "oldbalanceOrg REAL NOT NULL, oldbalanceDest REAL NOT NULL,")
    with closing(db.connect()) as con:
        con.executescript(old)
    db.seed("fixture")
    tx=int(db.query("SELECT tx_id FROM alerts LIMIT 1").iloc[0,0])
    db.review(tx,0,"Investigating",None,"Migration history")
    tables=["transactions","alerts","notes","seeds","settings"]
    before=[db.query("SELECT * FROM "+t+" ORDER BY rowid") for t in tables]
    db.initialize()
    db.initialize()
    for t,original in zip(tables,before):
        pd.testing.assert_frame_equal(original,db.query("SELECT * FROM "+t+" ORDER BY rowid"))
    assert db.query("PRAGMA foreign_key_check").empty
    cols=db.query("PRAGMA table_info(transactions)").set_index("name")
    assert (cols.loc[["oldbalanceOrg","oldbalanceDest"],"notnull"]==0).all()


@pytest.fixture
def release(tmp_path,monkeypatch):
    archive=ROOT/"data/paysim-models-no-balances.zip"
    if not archive.exists():
        pytest.skip("Requires the user's balance-free Colab export")
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read("manifest.json"))
    version=m["version"]
    if not (MODELS/version).is_dir():
        pytest.skip("Import the trusted Colab release before running artifact integration tests")
    monkeypatch.setattr(engine,"active",lambda:version)
    monkeypatch.setattr(db,"DB",tmp_path/"ledger.sqlite3")
    db.initialize()
    db.seed(version)
    return version


@pytest.mark.parametrize("name",import_bundle.NAMES)
def test_saved_scores_explanations_and_thresholds(release,name):
    m,report=engine.metadata(release)
    ref=pd.read_csv(MODELS/release/"reference.csv",float_precision="round_trip")
    core=ref[m["scoring_inputs"]]
    settings={**db.settings(release),"model":name,"threshold":report[name]["threshold"]}
    def score(frame,cutoff):
        return engine.predict(frame,release,name,cutoff,settings["review"],settings["high"])[0]
    full=score(core,settings["threshold"])
    np.testing.assert_allclose(full.score,ref["score_"+name],rtol=1e-5,atol=1e-7)
    np.testing.assert_array_equal(full.predicted,ref["score_"+name]>=settings["threshold"])
    scored=batch.score_csv(core.to_csv(index=False).encode(),release,settings)
    np.testing.assert_array_equal(scored.predicted,full.predicted)
    np.testing.assert_allclose(scored.score,full.score,atol=1e-12)
    assert scored.error.eq("").all() and full[["oldbalanceOrg","oldbalanceDest"]].isna().all().all()
    changed=score(core.assign(oldbalanceOrg="unavailable",oldbalanceDest=999999.),settings["threshold"])
    np.testing.assert_array_equal(changed.score,full.score)
    rows=[full.score.idxmax(),full.score.idxmin()]
    for ix in rows:
        row=core.loc[[ix]]
        p=float(score(row,settings["threshold"]).score.iloc[0])
        terms,bias,units=engine.explain(row,release,name)
        assert list(terms.index)==report[name]["selected_features"]
        assert not any("balance" in term or term in ("origin_fraction","empties_origin","destination_empty") for term in terms.index)
        total=bias+terms.sum()
        reconstructed=1/(1+np.exp(-total)) if "log-odds" in units else total
        assert float(reconstructed)==pytest.approx(p,abs=1e-5)
        assert score(row,p).predicted.iloc[0]==1
        if p<1:
            assert score(row,np.nextafter(p,1.)).predicted.iloc[0]==0
    ids=db.store(full.iloc[:2],release,name,settings["threshold"],"Offline test")
    assert len(ids)==2
    assert db.query("SELECT * FROM transactions WHERE source='Offline test' AND oldbalanceOrg IS NULL").shape[0]==2
    with pytest.raises(ValueError,match="Missing columns"):
        score(core.drop(columns="amount"),settings["threshold"])


def test_real_release_audit(release):
    result=audit_bundle.audit(ROOT/"data/paysim-models-no-balances.zip")
    manifest,_=engine.metadata(release)
    assert result["validation_selected_model"]==manifest["best"]==db.settings(release)["model"]
    assert set(result["replay"])==set(import_bundle.NAMES)


@pytest.mark.parametrize("module,view",[
    ("overview","overview"),("scoring","prediction"),("scoring","batch_page"),("scoring","live"),
    ("cases","transactions"),("cases","investigations"),("intelligence","analytics"),("intelligence","model_lab"),
    ("intelligence","explain_page"),("intelligence","drift_page"),("operations","performance"),("operations","settings_page")])
def test_installed_release_views(release,module,view):
    if view=="drift_page":
        settings=db.settings(release)
        sample=fixtures.transactions(32)[engine.request_fields(release)]
        out,_=engine.predict(sample,release,settings["model"],settings["threshold"],settings["review"],settings["high"])
        db.store(out,release,settings["model"],settings["threshold"],"Offline drift")
    app=AppTest.from_string(f"from views.{module} import {view}\n{view}()",default_timeout=60).run()
    assert not app.exception,[e.message for e in app.exception]
    if view=="prediction":
        assert len(app.number_input)==2
        assert app.selectbox[0].value=="xgboost"
        app.button[0].click().run()
        assert not app.exception
        row=db.query("SELECT model,threshold,oldbalanceOrg FROM transactions WHERE source='Manual input'").iloc[0]
        assert row.model=="xgboost" and row.threshold==engine.metadata(release)[1]["xgboost"]["threshold"]
        assert pd.isna(row.oldbalanceOrg)
    if view=="model_lab":
        original=ROOT/"data/paysim-models.zip"
        if original.exists():
            with zipfile.ZipFile(original) as archive:
                research=json.loads(archive.read("manifest.json"))
            if (MODELS/research["version"]).is_dir() and research["splits"]==engine.metadata(release)[0]["splits"]:
                assert any("Compare research releases" in e.label for e in app.expander)
