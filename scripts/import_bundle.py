"""Activate a trusted cloud export after integrity and inference parity checks."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

from src.config import MODELS, ROOT
from src.engine import load_pair
from src.features import INPUTS, engineer, validate

NAMES = ("baseline","logistic","forest","xgboost")
FILES = {"reference.csv","history.csv","inspection.json","evaluation.json","baseline.joblib",
         "logistic.joblib","forest.joblib","xgboost.ubj",*[n+"-prep.joblib" for n in NAMES]}
CLEAN_FEATURES = ["log_amount","hour_sin","hour_cos","type_PAYMENT","type_TRANSFER",
                  "type_CASH_OUT","type_DEBIT","type_CASH_IN"]


def verify_feature_policy(manifest, prep, report):
    """Verify the serialized input allowlist on exports from the audited notebook."""
    if "feature_policy" not in manifest:
        return  # Original balance-feature experiment.
    if (manifest["feature_policy"]!="paysim_no_balances" or manifest.get("scoring_inputs")!=["step","type","amount"]
            or manifest.get("allowed_features")!=CLEAN_FEATURES):
        raise ValueError("Unrecognized scoring feature policy")
    if list(prep.named_steps)!=["allowed","selection","scale"]:
        raise ValueError("Unexpected balance-free preprocessor")
    gate=prep["allowed"]
    if gate.remainder!="drop" or gate.transformers!=[("keep","passthrough",CLEAN_FEATURES)]:
        raise ValueError("Preprocessor does not enforce the balance-free allowlist")
    selected=np.asarray(CLEAN_FEATURES)[prep["selection"].get_support()].tolist()
    if selected!=report["selected_features"]:
        raise ValueError("Selected feature names disagree with fitted selector")


def install(archive, root=MODELS):
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        with zipfile.ZipFile(archive) as z:
            if len(z.infolist())!=len(FILES)+1 or set(z.namelist())!=FILES|{"manifest.json"}:
                raise ValueError("Unexpected archive members")
            if sum(i.file_size for i in z.infolist())>120_000_000:
                raise ValueError("Export exceeds 120 MB")
            if shutil.disk_usage(root).free < 10_000_000_000 + 120_000_000:
                raise ValueError("Disk reserve too low for import")
            for name in z.namelist():
                with z.open(name) as src,(stage/name).open("wb") as dest:
                    shutil.copyfileobj(src,dest)
        m = json.loads((stage/"manifest.json").read_text())
        version = m["version"]
        if not re.fullmatch("[a-f0-9]{32}",version) or m["schema"]!=1 or m["inputs"]!=INPUTS or m["best"] not in NAMES[1:]:
            raise ValueError("Incompatible model manifest")
        versions = {n:md.version(n) for n in ("numpy","pandas","scikit-learn","scipy","joblib","xgboost-cpu")}
        if m["versions"]!=versions or m["python"]!="3.12" or sys.version_info[:2]!=(3,12):
            raise ValueError("Environment differs from cloud pins")
        feature_bytes = (ROOT/"src/features.py").read_text(encoding="utf-8").replace("\r\n","\n").rstrip()+"\n"
        if hashlib.sha256(feature_bytes.encode()).hexdigest()!=m["feature_sha256"]:
            raise ValueError("Feature implementation differs from the notebook")
        if m["files"]!={n:hashlib.sha256((stage/n).read_bytes()).hexdigest() for n in FILES}:
            raise ValueError("Checksum mismatch")
        refs = pd.read_csv(stage/"reference.csv",float_precision="round_trip")
        x,errors = validate(refs)
        if x.empty or errors.ne("").any() or not refs.isFraud.isin([0,1]).all():
            raise ValueError("Invalid reference data")
        report = json.loads((stage/"evaluation.json").read_text())
        for name in NAMES:
            if not 0<=report[name]["threshold"]<=1:
                raise ValueError("Invalid threshold")
            prep,model = load_pair(stage,name)
            verify_feature_policy(m,prep,report[name])
            actual = model.predict_proba(prep.transform(engineer(x)))[:,1]
            if not np.allclose(actual,refs["score_"+name],atol=1e-5,rtol=1e-5):
                raise ValueError("Local score mismatch for "+name)
            if m.get("feature_policy")=="paysim_no_balances":
                changed=x.assign(oldbalanceOrg=0.,oldbalanceDest=123456.)
                if not np.array_equal(actual,model.predict_proba(prep.transform(engineer(changed)))[:,1]):
                    raise ValueError("Balance perturbation changed "+name+" predictions")
        dest = root/version
        if dest.exists():
            if (dest/"manifest.json").read_bytes()!=(stage/"manifest.json").read_bytes():
                raise ValueError("Version already exists with different contents")
            if any(hashlib.sha256((dest/n).read_bytes()).hexdigest()!=m["files"][n] for n in FILES):
                raise ValueError("Installed version failed its integrity check")
        else:
            stage.rename(dest)
        with tempfile.NamedTemporaryFile(dir=root,delete=False,mode="w",suffix=".tmp") as f:
            json.dump({"version":version},f)
        os.replace(f.name,root/"active.json")
    return version


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__+" Only use your own notebook export.")
    cli.add_argument("archive",type=Path)
    print("Activated",install(cli.parse_args().archive))

