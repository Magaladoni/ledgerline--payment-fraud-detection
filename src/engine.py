"""Lazy inference and signed explanations for the exact saved decision."""
import json
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from . import fixtures, monitor
from .config import MODELS
from .features import INPUTS, LIMIT, TYPES, engineer, validate


def active() -> str:
    pointer = MODELS/"active.json"
    return json.loads(pointer.read_text())["version"] if pointer.exists() else "fixture"


@lru_cache(maxsize=3)
def metadata(version):
    if version=="fixture":
        return {"version":"fixture","best":"fixture","source":"Synthetic demonstration"},{}
    directory = MODELS/version
    return tuple(json.loads((directory/f).read_text()) for f in ("manifest.json","evaluation.json"))


def request_fields(version):
    return metadata(version)[0].get("scoring_inputs",INPUTS)


def validate_request(frame, version):
    """Validate only the scoring contract. Optional balance context can be missing."""
    required=request_fields(version)
    if required==INPUTS:
        return validate(frame)
    missing=set(required)-set(frame)
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    x=frame.reindex(columns=INPUTS).copy()
    x["type"]=x["type"].astype("string").str.strip().str.upper()
    errors=pd.Series("",index=x.index,dtype=str)
    errors.loc[~x.type.isin(TYPES)]="Unknown transaction type"
    for field in ("step","amount","oldbalanceOrg","oldbalanceDest"):
        x[field]=pd.to_numeric(x[field],errors="coerce").astype(float)
    step=x.step
    errors.loc[~step.between(1,1000000) | step.mod(1).ne(0)]="Invalid step"
    errors.loc[~x.amount.between(0,LIMIT)]="Invalid amount"
    for field in ("oldbalanceOrg","oldbalanceDest"):
        x[field]=x[field].where(x[field].between(0,LIMIT))
    return x,errors


def load_pair(directory, name):
    import joblib
    prep = joblib.load(directory/(name+"-prep.joblib"))
    if name=="xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_jobs=1)
        model.load_model(directory/"xgboost.ubj")
        model.set_params(n_jobs=1)
    else:
        model = joblib.load(directory/(name+".joblib"))
        if name=="forest":
            model.n_jobs = 1
    return prep,model


@lru_cache(maxsize=2)
def model_pair(version,name):
    start = perf_counter()
    try:
        pair = load_pair(MODELS/version,name)
    except Exception as exc:
        monitor.record("model_load",start,error=exc)
        raise
    monitor.record("model_load",start)
    return pair


def infer(x: pd.DataFrame, version: str, name: str) -> np.ndarray:
    if version=="fixture" and name=="fixture":
        return fixtures.scores(x)
    prep,model = model_pair(version,name)
    return model.predict_proba(prep.transform(engineer(x)))[:,1]


def predict(frame: pd.DataFrame, version: str, name: str, threshold: float,
            review: float, high: float) -> tuple[pd.DataFrame, float]:
    """Validate and score a batch, returning persisted decision fields and elapsed milliseconds."""
    start = perf_counter()
    try:
        if not (0<=threshold<=1 and 0<=review<high<=1):
            raise ValueError("Thresholds must lie in [0,1], with review below high.")
        x, errors = validate_request(frame,version)
        if errors.ne("").any() or x.empty:
            raise ValueError(next(iter(errors[errors.ne("")]),"Empty input"))
        score = np.asarray(infer(x,version,name),dtype=float)
        predicted = score >= threshold
        risk = np.select([score>=high,score>=review],["High","Elevated"],default="Low")
        action = np.select([predicted,score>=review],["Flag","Review"],default="Allow")
        result = x.assign(score=score,predicted=predicted.astype(int),risk=risk,action=action)
    except Exception as exc:
        monitor.record("prediction",start,len(frame),exc)
        raise
    return result, monitor.record("prediction",start,len(frame))


def explain(row: pd.DataFrame, version: str, name: str) -> tuple[pd.Series, float, str]:
    """Compute additive contributions on the estimator's own output scale."""
    x,errs = validate_request(row,version)
    if errs.ne("").any() or len(x)!=1:
        raise ValueError("Choose one valid transaction")
    if version=="fixture":
        return fixtures.terms(x).iloc[0],-4.4,"fixture log-odds"
    prep,model = model_pair(version,name)
    z = prep.transform(engineer(x))
    names = metadata(version)[1][name]["selected_features"]
    if name=="xgboost":
        from xgboost import DMatrix
        values = model.get_booster().predict(DMatrix(z),pred_contribs=True)[0]
        return pd.Series(values[:-1],index=names),float(values[-1]),"log-odds (TreeSHAP)"
    if name=="logistic":
        return pd.Series(z[0]*model.coef_[0],index=names),float(model.intercept_[0]),"log-odds"
    if name=="baseline":
        return pd.Series(0.,index=names),float(model.class_prior_[1]),"probability"
    values = np.zeros(len(names))
    base = 0.
    for tree in model.estimators_:
        t = tree.tree_
        counts = t.value[:,0,:]
        probs = counts[:,1]/counts.sum(axis=1)
        node = 0
        base += probs[0]
        while t.children_left[node]!=t.children_right[node]:
            feature = t.feature[node]
            child = t.children_left[node] if z[0,feature]<=t.threshold[node] else t.children_right[node]
            values[feature] += probs[child]-probs[node]
            node = child
    return pd.Series(values/len(model.estimators_),index=names),base/len(model.estimators_),"probability (tree paths)"

