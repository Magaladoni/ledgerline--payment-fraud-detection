import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import database as db, engine
from src.config import LABELS
from .common import BLUE, ORANGE, TEAL, bars, chart, context, header, metrics, money, table
from src.features import TYPES


def overview():
    v,s=context()
    header("Executive overview","Transaction activity, model decisions and confirmed outcomes across your local ledger.")
    bounds=db.query("SELECT MIN(time) first, MAX(time) last FROM transactions WHERE version=?",[v]).iloc[0]
    first,last=pd.Timestamp(bounds["first"]).date(),pd.Timestamp(bounds["last"]).date()
    a,b=st.columns([1,1])
    chosen=a.date_input("Reporting period",(first,last),key="period_"+v)
    kinds=b.multiselect("Transaction types",TYPES,default=list(TYPES))
    if len(chosen)!=2:
        st.info("Select both ends of the reporting period.")
        return
    clause,args=db.where(v,*chosen,kinds)
    q=db.query("""SELECT count(*) n, sum(amount) value, avg(amount) mean_amount,
        SUM(COALESCE(outcome,known)=1) fraud,SUM(COALESCE(outcome,known)=0) genuine,
        SUM(CASE WHEN predicted=1 THEN amount ELSE 0 END) exposure,
        SUM(risk='High') high, SUM(predicted) flagged FROM transactions"""+clause,args).fillna(0).iloc[0]
    if not q.n:
        st.info("No transactions in this reporting period.")
        return
    alerts=db.query("SELECT COUNT(*) n FROM alerts JOIN transactions ON tx_id=id"+clause+
                    " AND alerts.status IN ('Open','Investigating')",args).iloc[0,0]
    st.html(f'<div class="summaryband"><div>TRANSACTION VALUE · SIMULATED UNITS</div><strong>{money(q.value)}</strong><p>{int(q.n):,} transactions in the selected period</p></div>')
    known=q.fraud+q.genuine
    metrics([("Labelled genuine",f"{int(q.genuine):,}"),("Labelled fraud",f"{int(q.fraud):,}"),
        ("Fraud among labelled",f"{q.fraud/known:.2%}" if known else "—"),("Unresolved alerts",str(alerts))])
    trend=db.query("SELECT substr(time,1,10) day,count(*) volume,sum(predicted) flags,sum(COALESCE(outcome,known)=1) fraud FROM transactions"+clause+" GROUP BY day ORDER BY day",args)
    a,b=st.columns([1.7,1])
    with a:
        st.subheader("Transaction activity")
        fig=go.Figure(go.Scatter(x=trend.day,y=trend.volume,mode="lines+markers",line=dict(color=TEAL,width=3),fill="tozeroy",fillcolor="rgba(0,168,140,.12)",name="Volume"))
        fig.add_scatter(x=trend.day,y=trend.fraud,name="Labelled fraud",line=dict(color=ORANGE))
        fig.add_scatter(x=trend.day,y=trend["flags"],name="Predicted flags",line=dict(color=BLUE,dash="dot"))
        chart(fig)
    with b:
        st.subheader("Transaction mix")
        cats=db.query("SELECT type,count(*) n FROM transactions"+clause+" GROUP BY type ORDER BY n DESC",args)
        chart(go.Figure(go.Pie(labels=cats.type,values=cats.n,hole=.62,textinfo="percent",marker_colors=[TEAL,BLUE,ORANGE,"#7a70aa","#91bcad"])))
    metrics([("Average amount",money(q.mean_amount)),("Predicted flag value",money(q.exposure)),("High risk",str(int(q.high))),("Predicted flags",str(int(q.flagged)))])
    a,b=st.columns([1,1.5])
    with a:
        st.subheader("Risk distribution")
        risk=db.query("SELECT risk,count(*) n FROM transactions"+clause+" GROUP BY risk",args)
        bars(risk.risk,risk.n,"Transactions")
    with b:
        st.subheader("Recent flagged decisions")
        table(db.query("SELECT id,time,type,amount,round(score,3) score,status FROM transactions"+clause+
                       " AND predicted=1 ORDER BY time DESC,id DESC LIMIT 8",args))
    report=engine.metadata(v)[1]
    if report:
        r=report[s["model"]]
        st.caption(f'{LABELS[s["model"]]} · Held-out AP {r["ap"]:.3f} · recall at validation threshold {r["test"]["recall"]:.1%}')
    else:
        st.caption("Fixture rules are active. Held-out model performance becomes available after importing your cloud export.")

