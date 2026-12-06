import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import database as db, engine
from src.config import LABELS, MODELS
from src.features import TYPES
from src.drift import psi
from .common import ORANGE, TEAL, bars, chart, context, header, metrics, money, options, show_explanation, table


@st.cache_data(max_entries=4,show_spinner=False)
def history(version):
    return pd.read_csv(MODELS/version/"history.csv")


def analytics():
    v,s=context()
    header("Fraud analytics","Explore labelled outcomes, balance patterns and the value exposed by missed decisions.")
    if v!="fixture":
        with st.expander("PaySim historical aggregates",expanded=True):
            hist=history(v)
            kinds=st.multiselect("Historical transaction types",TYPES,default=list(TYPES))
            series=hist[hist.type.isin(kinds)].groupby("day",as_index=False)[["transactions","labelled_fraud","fraud_value"]].sum()
            st.line_chart(series,x="day",y="labelled_fraud",color=ORANGE)
            table(series)
    st.caption("Local analysis uses up to 5,000 most recent records. A confirmed investigation outcome takes precedence over the source label.")
    data=db.query("""SELECT type,amount,oldbalanceOrg,oldbalanceDest,risk,score,predicted,time,
        COALESCE(outcome,known) actual FROM transactions WHERE version=? ORDER BY time DESC,id DESC LIMIT 5000""",[v])
    if data.empty:
        st.info("Record a transaction to begin.")
        return
    labelled=data.dropna(subset=["actual"]).copy()
    if labelled.empty:
        st.info("Record confirmed outcomes to compare decisions with labels.")
    else:
        labelled["outcome"]=np.where(labelled.actual.eq(1),"Fraud","Genuine")
        a,b=st.columns(2)
        with a:
            st.subheader("Outcomes by type")
            fig=go.Figure()
            for label,color in [("Genuine",TEAL),("Fraud",ORANGE)]:
                counts=labelled[labelled.outcome.eq(label)].type.value_counts()
                fig.add_bar(x=counts.index,y=counts.values,name=label,marker_color=color)
            fig.update_layout(barmode="stack")
            chart(fig)
        with b:
            st.subheader("Amount by outcome")
            fig=go.Figure()
            for label,color in [("Genuine",TEAL),("Fraud",ORANGE)]:
                fig.add_trace(go.Box(y=labelled.loc[labelled.outcome.eq(label),"amount"],name=label,marker_color=color,boxpoints=False))
            chart(fig)
        missed=labelled[(labelled.predicted==0)&(labelled.actual==1)]
        false=labelled[(labelled.predicted==1)&(labelled.actual==0)]
        metrics([("Label coverage",f"{len(labelled)/len(data):.1%}"),("Labelled fraud share",f"{labelled.actual.mean():.1%}"),
                 ("False positives",str(len(false))),("Missed fraud value",money(missed.amount.sum()))])
        st.caption(f"{len(missed)} labelled fraud cases fell below their recorded flag threshold. Values use simulated currency units.")
        trend=labelled.assign(day=labelled.time.str[:10]).groupby("day").actual.sum()
        st.subheader("Labelled fraud over time")
        st.line_chart(trend,color=ORANGE)
    a,b=st.columns(2)
    with a:
        st.subheader("Balance and score correlation")
        corr=data[["amount","oldbalanceOrg","oldbalanceDest","score"]].apply(pd.to_numeric).corr()
        chart(go.Figure(go.Heatmap(z=corr,x=corr.columns,y=corr.index,zmin=-1,zmax=1,colorscale="BrBG",text=corr.round(2),texttemplate="%{text}")))
    with b:
        st.subheader("High-risk patterns")
        hi=data[data.risk.eq("High")].copy()
        hi["full_balance"]=(hi.oldbalanceOrg>0)&(abs(hi.amount-hi.oldbalanceOrg)<=.01)
        table(hi.groupby("type").agg(records=("type","size"),mean_amount=("amount","mean"),known_origin_balances=("oldbalanceOrg","count"),full_balance_requests=("full_balance","sum")).reset_index())
        st.caption("Full-balance counts use recorded origin balances and a 0.01-unit tolerance. Balances are optional ledger context in the balance-free release.")


def model_lab():
    v,s=context()
    header("Model laboratory","Explore held-out test performance and validation-selected operating thresholds.")
    if v=="fixture":
        st.info("Import a cloud export to compare the baseline, Logistic Regression, Random Forest and XGBoost. Fixture rules have no training or held-out evaluation results.")
        st.code(r".\.venv\Scripts\python.exe -m scripts.import_bundle data\paysim-models-no-balances.zip",language="powershell")
        return
    m,report=engine.metadata(v)
    st.write(f"Cloud recommendation · {LABELS[m['best']]}  |  Active model · {LABELS[s['model']]}")
    if m.get("feature_policy") != "paysim_no_balances":
        st.warning("This PaySim experiment uses opening balances. The dataset publisher flags balance columns as affected by fraud cancellation. Interpret the scores as simulator results.")
    data=pd.DataFrame([dict(model=LABELS[n],training_accuracy=r["train_accuracy"],validation_accuracy=r["validation"]["accuracy"],
        **{k:r["test"][k] for k in ("accuracy","precision","recall","specificity","f1")},
        validation_AP=r["val_ap"],test_AP=r["ap"],ROC_AUC=r["roc_auc"],PR_area_trapezoidal=r["pr_auc"],training_s=r["training_s"],
        median_ms=r["latency_ms"],size_KiB=r["size_bytes"]/1024) for n,r in report.items()])
    table(data)
    if m.get("splits"):
        comparison=[]
        for path in sorted(MODELS.glob("*/manifest.json")):
            release,results=engine.metadata(path.parent.name)
            if release.get("splits")!=m["splits"] or release["files"]["history.csv"]!=m["files"]["history.csv"]:
                continue
            policy="Balance-free" if release.get("feature_policy")=="paysim_no_balances" else "Balance-inclusive"
            for model,result in results.items():
                if model=="baseline":
                    continue
                counts=result["test"]
                comparison.append(dict(release=release["version"][:8],features=policy,model=LABELS[model],
                    validation_AP=result["val_ap"],test_AP=result["ap"],precision=counts["precision"],
                    recall=counts["recall"],F1=counts["f1"],TP=counts["matrix"][1][1],
                    FP=counts["matrix"][0][1],FN=counts["matrix"][1][0]))
        if len({row["release"] for row in comparison})>1:
            with st.expander("Compare research releases on the same PaySim cohort"):
                st.caption("Each model uses its own validation-selected cutoff. Research comparison leaves the active scorer unchanged.")
                table(pd.DataFrame(comparison))
    prevalence=report["baseline"]["ap"]
    st.caption(f"Average precision (AP) for the constant baseline equals test prevalence ({prevalence:.4%}). Its trapezoidal area includes the synthetic endpoint at recall 0 and precision 1.")
    measure=st.selectbox("Compare metric",list(data.columns[1:]))
    bars(data.model,data[measure],measure)
    a,b=st.columns(2)
    for col,key,title,xlab,ylab in [(a,"roc","ROC curves","False positive rate","True positive rate"),(b,"pr","Precision–recall curves","Recall","Precision")]:
        with col:
            st.subheader(title)
            fig=go.Figure()
            for n,r in report.items():
                x,y=r["curves"][key]
                if n=="baseline" and key=="pr":
                    fig.add_scatter(x=[1],y=[prevalence],mode="markers",name="Constant prior")
                    fig.add_hline(y=prevalence,line_dash="dot")
                else:
                    fig.add_scatter(x=x,y=y,mode="lines",name=LABELS[n])
            fig.update_xaxes(title=xlab)
            fig.update_yaxes(title=ylab)
            chart(fig)
    name=st.selectbox("Inspect model",list(report),index=list(report).index(s["model"]),format_func=LABELS.get)
    r=report[name]
    st.caption(f"Validation-selected threshold {r['threshold']!r}. Counts below use that exact cutoff.")
    row=r["test"]
    if st.checkbox("Explore alternative test thresholds"):
        t=st.slider("Exploration threshold",0,100,int(round(100*r["threshold"])),format="%d%%")
        row=r["sweep"][t]
        st.caption(f"Exploratory test operating point {t/100:.2f}.")
    metrics([("Precision",f"{row['precision']:.1%}"),("Recall",f"{row['recall']:.1%}"),("False positive rate",f"{row['fpr']:.1%}"),("Missed value",money(row["missed_value"]))])
    a,b=st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        chart(go.Figure(go.Heatmap(z=row["matrix"],x=["Predict genuine","Predict fraud"],y=["Actual genuine","Actual fraud"],text=row["matrix"],texttemplate="%{text}",colorscale="Teal",showscale=False)))
    with b:
        st.subheader("Feature importance")
        imp=pd.Series(r["importance"]).sort_values()
        chart(go.Figure(go.Bar(x=imp,y=imp.index,orientation="h",marker_color=TEAL)))
    st.caption(f"Illustrative review expense {money(row['review_cost'])} at five units per flag. Accuracy counts every transaction equally, so rare fraud can be missed despite high accuracy.")


def explain_page():
    v,s=context()
    header("Decision explanations","Inspect how individual inputs contributed to a stored decision.")
    name=st.selectbox("Model",options(v),format_func=LABELS.get,index=options(v).index(s["model"]))
    if v!="fixture":
        importance=pd.Series(engine.metadata(v)[1][name]["importance"]).sort_values()
        st.subheader("Global feature importance")
        chart(go.Figure(go.Bar(y=importance.index,x=importance,orientation="h",marker_color=TEAL)))
        st.caption({"xgboost":"Mean absolute TreeSHAP contribution on validation rows.","forest":"Mean reduction in tree impurity.","logistic":"Absolute standardized logistic coefficients.","baseline":"The baseline uses the training class prior."}[name])
    else:
        st.info("Fixture mode explains the hand-written scoring rule. Import cloud artifacts for trained feature importance.")
    records=db.query("SELECT * FROM transactions WHERE version=? AND model=? ORDER BY id DESC LIMIT 200",[v,name])
    if records.empty:
        st.info("Score a transaction with this model to inspect its explanation.")
        return
    tx=st.selectbox("Stored transaction",records.id.tolist())
    row=records[records.id.eq(tx)]
    metrics([("Recorded score",f"{row.iloc[0].score:.4f}"),("Decision",row.iloc[0].action)])
    st.caption(f"Recorded classification threshold · {float(row.iloc[0].threshold)!r}")
    show_explanation(row,v,name)


def drift_page():
    v,s=context()
    header("Drift monitoring","Compare recent inputs with the fixed reference history for this scoring version.")
    ref_source="Fixture history" if v=="fixture" else "PaySim reference"
    name=s["model"]
    ref=db.query("SELECT * FROM transactions WHERE version=? AND source=? LIMIT 1500",[v,ref_source])
    recent=db.query("SELECT * FROM transactions WHERE version=? AND model=? AND source<>? ORDER BY id DESC LIMIT 1000",[v,name,ref_source])
    metrics([("Reference rows",str(len(ref))),("Recent rows",str(len(recent))),("Reference",ref_source)])
    if len(recent)<30:
        st.info(f"Collect {30-len(recent)} more decisions with {LABELS[name]} to calculate PSI. Manual, batch and simulated stream records count toward this window.")
    else:
        if v!="fixture":
            # Reference scores must come from the same model selected for the recent cohort.
            ref=pd.read_csv(MODELS/v/"reference.csv").rename(columns={"score_"+name:"score"})
        rows=[]
        ref["hour"]=(ref.step-1)%24
        recent["hour"]=(recent.step-1)%24
        fields=["amount","type","hour","score"]
        if "oldbalanceOrg" in engine.request_fields(v):
            fields.extend(["oldbalanceOrg","oldbalanceDest"])
        for field in fields:
            value=psi(ref[field],recent[field],field=="type")
            rows.append({"Feature":field,"PSI":value,"Assessment":"Investigate" if value>=.25 else "Watch" if value>=.1 else "Stable"})
        table(pd.DataFrame(rows))
        st.caption("PSI ≥ 0.10 prompts observation. At ≥ 0.25, inspect source mix, validation and labels before considering cloud retraining. These are heuristic thresholds.")
        a,b=st.columns(2)
        for col,df,title in [(a,ref,"Reference amounts"),(b,recent,"Recent amounts")]:
            with col:
                st.subheader(title)
                chart(go.Figure(go.Histogram(x=np.log1p(df.amount),nbinsx=25,marker_color=TEAL)))
        st.caption("Histograms show log(1 + amount).")
    confirmed=recent.dropna(subset=["outcome"])
    if len(confirmed)>=30 and confirmed.outcome.nunique()==2:
        positives=confirmed[confirmed.outcome.eq(1)]
        recall=positives.predicted.mean()
        st.metric("Recent confirmed recall",f"{recall:.1%}")
        if v!="fixture":
            st.caption(f"Historical test recall at the validation threshold: {engine.metadata(v)[1][name]['test']['recall']:.1%}. Operational thresholds and investigation selection can differ.")
    else:
        st.caption("Performance comparison requires 30 investigator-confirmed recent outcomes with both classes represented.")
    st.markdown("**Data drift** measures a change in inputs. **Concept drift** changes the relationship between inputs and fraud. **Performance degradation** is a measured decline in quality on labelled decisions.")

