"""Audit an imported PaySim release against its original ZIP. Uses saved-model inference only."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from src.config import MODELS
from src.engine import load_pair
from src.features import engineer
from scripts.import_bundle import verify_feature_policy


def check_metrics(report, split):
    """Reconstruct classification metrics directly from one exported confusion matrix."""
    (tn,fp),(fn,tp)=report["matrix"]
    total=tn+fp+fn+tp
    if total!=split["rows"] or tp+fn!=split["frauds"]:
        raise ValueError("Confusion matrix disagrees with split counts")
    expected={"accuracy":(tn+tp)/total,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
              "f1":2*tp/max(1,2*tp+fp+fn),"specificity":tn/max(1,tn+fp),"fpr":fp/max(1,tn+fp)}
    if any(not math.isclose(report[k],v,abs_tol=1e-12) for k,v in expected.items()):
        raise ValueError("Classification metric disagrees with counts")


def audit(archive):
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read("manifest.json"))
        directory=MODELS/manifest["version"]
        if (directory/"manifest.json").read_bytes()!=z.read("manifest.json"):
            raise ValueError("Import this trusted archive before auditing")
        for name,digest in manifest["files"].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
                raise ValueError("Integrity mismatch: "+name)
        evaluation=json.loads(z.read("evaluation.json"))
        inspection=json.loads(z.read("inspection.json"))
        history=list(csv.DictReader(io.StringIO(z.read("history.csv").decode())))
        ref=pd.read_csv(io.BytesIO(z.read("reference.csv")),float_precision="round_trip")
    train,val,test=manifest["splits"]
    if not train["step_max"]<val["step_min"]<=val["step_max"]<test["step_min"]:
        raise ValueError("Overlapping exported hour ranges")
    for field,hfield,ifield in [("rows","transactions","retained"),("frauds","labelled_fraud","positive")]:
        if sum(s[field] for s in manifest["splits"])!=inspection[ifield] or sum(int(r[hfield]) for r in history)!=inspection[ifield]:
            raise ValueError("Cohort counts do not reconcile")
    if not ref.step.between(test["step_min"],test["step_max"]).all():
        raise ValueError("Reference rows outside test time range")
    encoded=engineer(ref)
    result={"version":manifest["version"],"splits":manifest["splits"],"reference_rows":len(ref),
            "reference_frauds":int(ref.isFraud.sum()),"reference_exact_feature_duplicates":int(ref[manifest["inputs"]].duplicated().sum()),
            "reference_balance_rule":pd.crosstab(ref.isFraud,encoded.empties_origin).reindex(index=[0,1],columns=[0,1],fill_value=0).values.tolist(),
            "replay":{}}
    for name,r in evaluation.items():
        check_metrics(r["test"],test)
        check_metrics(r["validation"],val)
        for operating_point in r["sweep"]:
            check_metrics(operating_point,test)
        prep,model=load_pair(directory,name)
        verify_feature_policy(manifest,prep,r)
        actual=model.predict_proba(prep.transform(encoded))[:,1].astype(float)
        stored=ref["score_"+name].to_numpy()
        if not np.allclose(actual,stored,atol=1e-5,rtol=1e-5):
            raise ValueError("Reference score mismatch: "+name)
        result["replay"][name]={"max_abs_score_error":float(np.max(np.abs(actual-stored))),
                                "local_flags":int((actual>=r["threshold"]).sum()),
                                "scaler_training_rows":int(prep["scale"].n_samples_seen_)}
        if prep["scale"].n_samples_seen_!=train["rows"]:
            raise ValueError("Scaler sample count disagrees with training partition")
        if "empties_origin" in r["selected_features"] and name=="xgboost":
            j=r["selected_features"].index("empties_origin")
            count=round(float(prep["scale"].mean_[j])*train["rows"])
            fraction=r["importance"]["empties_origin"]/sum(r["importance"].values())
            result["depletion_feature"]={"training_rows_with_indicator":count,"fraction_of_reported_mean_abs_shap":fraction}
    prevalence=test["frauds"]/test["rows"]
    baseline=evaluation["baseline"]
    recall,precision=baseline["curves"]["pr"]
    area=float(np.trapz(precision[::-1],recall[::-1]))
    if not math.isclose(baseline["ap"],prevalence) or not math.isclose(baseline["pr_auc"],area):
        raise ValueError("Constant baseline curve disagrees with AP or trapezoidal area")
    result["baseline"]={"average_precision":prevalence,"trapezoidal_area":area,
                        "always_genuine_accuracy":1-prevalence}
    if manifest.get("feature_policy")=="paysim_no_balances":
        for fold in inspection["cv_hours"]:
            if not train["step_min"]<=fold["train_end"]<fold["validate_start"]<=fold["validate_end"]<=train["step_max"]:
                raise ValueError("Validation fold exceeds training hours")
        for split,diagnostic in zip(manifest["splits"],inspection["balance_rule_by_split"],strict=True):
            (tn,fp),(fn,tp)=diagnostic["full_balance_rule_matrix"]
            if ((diagnostic["step_min"],diagnostic["step_max"])!=(split["step_min"],split["step_max"])
                    or tn+fp+fn+tp!=split["rows"] or fn+tp!=split["frauds"]):
                raise ValueError("Depletion-rule audit disagrees with split")
        ablation=inspection["matched_xgboost_ablation"]["no_balance_family"]
        xgb=evaluation["xgboost"]
        if (ablation["validation_matrix"]!=xgb["validation"]["matrix"] or
                not math.isclose(ablation["validation_ap"],xgb["val_ap"],abs_tol=1e-12) or
                ablation["validation_threshold"]!=xgb["threshold"]):
            raise ValueError("Matched clean ablation differs from exported XGBoost")
        models=[n for n in evaluation if n!="baseline"]
        best_ap=max(evaluation[n]["val_ap"] for n in models)
        tied=[n for n in models if best_ap-evaluation[n]["val_ap"]<=1e-12]
        best_f1=max(evaluation[n]["validation"]["f1"] for n in tied)
        tied=[n for n in tied if best_f1-evaluation[n]["validation"]["f1"]<=1e-12]
        chosen="xgboost" if "xgboost" in tied else min(tied,key=lambda n:evaluation[n]["latency_ms"])
        if chosen!=manifest["best"]:
            raise ValueError("Manifest model choice disagrees with validation policy")
        result["validation_selected_model"]=chosen
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    print(json.dumps(audit(cli.parse_args().archive),indent=2))

