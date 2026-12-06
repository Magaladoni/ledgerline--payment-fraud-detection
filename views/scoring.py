import secrets
from time import monotonic

import pandas as pd
import streamlit as st

from src import batch, database as db, engine, fixtures
from src.config import LABELS, ROOT
from .common import context, header, inputs, metrics, model_controls, show_explanation, table


def prediction():
    v,s=context()
    header("Real-time prediction","Score an authorization request and save its decision to the ledger.")
    name,threshold=model_controls(v,s,"single")
    with st.form("single_score"):
        row=inputs("single",v)
        go=st.form_submit_button("Score transaction",type="primary",icon=":material/bolt:")
    if go:
        result,ms=engine.predict(row,v,name,threshold,s["review"],s["high"])
        ids=db.store(result,v,name,threshold,"Manual input",s["alerts"])
        st.session_state["last_score"]=(v,name,threshold,result,ms,ids[0])
    saved=st.session_state.get("last_score")
    if saved and saved[0]==v:
        _,name,t,result,ms,tx=saved
        item=result.iloc[0]
        st.subheader(f"Decision for transaction #{tx}")
        metrics([("Risk score",f"{item.score:.3f}"),("Action",item.action),("Risk category",item.risk),("Execution",f"{ms:.2f} ms")])
        st.caption(f'{LABELS[name]} · threshold {t!r} · classification {"Fraud flag" if item.predicted else "Genuine prediction"}')
        show_explanation(result,v,name)


def batch_page():
    v,s=context()
    header("Batch detection","Score a UTF-8 transaction CSV in 256-row chunks. Maximum 10,000 rows and 8 MiB.")
    fields=engine.request_fields(v)
    st.caption("Required columns · "+", ".join(fields))
    template=pd.read_csv(ROOT/"data/example.csv")[fields]
    st.download_button("Download CSV template",batch.export_csv(template),"transactions.csv","text/csv")
    file=st.file_uploader("Transaction CSV",type="csv")
    name,t=model_controls(v,s,"batch")
    if st.button("Run batch",disabled=file is None,type="primary"):
        st.session_state.pop("batch_result",None)
        try:
            with st.spinner("Scoring transactions…"):
                out=batch.score_csv(file.getvalue(),v,{**s,"model":name,"threshold":t})
            st.session_state.batch_result=(v,name,t,out,False)
        except (ValueError,UnicodeError,pd.errors.ParserError) as exc:
            st.error(str(exc))
    result=st.session_state.get("batch_result")
    if result and result[0]==v:
        _,name,t,out,stored=result
        good=out[out.error.eq("")]
        metrics([("Valid records",str(len(good))),("Rejected",str(len(out)-len(good))),("Flagged",str(int(good.get("predicted",pd.Series(dtype=float)).sum())))])
        st.caption(f"Results from {LABELS[name]} at threshold {t!r}. The preview shows the first 200 matching rows.")
        flagged=st.checkbox("Show only flagged records")
        preview=out[out.get("predicted",pd.Series(0,index=out.index)).eq(1)] if flagged else out
        table(preview.head(200),column_config={"score":st.column_config.ProgressColumn("Risk score",min_value=0,max_value=1)})
        st.download_button("Download all results",batch.export_csv(out),"scored-transactions.csv","text/csv")
        if st.button("Save valid records to ledger",disabled=stored or good.empty):
            db.store(good,v,name,t,"Batch upload",s["alerts"])
            st.session_state.batch_result=(v,name,t,out,True)
            st.rerun()
        if stored:
            st.success("Valid records saved.")


def live():
    v,s=context()
    header("Live monitoring","Simulated payment stream. Each tick scores a generated transaction while this page is open.")
    state=st.session_state
    state.setdefault("stream_state","Stopped")
    state.setdefault("stream_count",0)
    state.setdefault("stream_elapsed",0.)
    speed=st.slider("Seconds per transaction",1,10,int(s["speed"]))
    a,b,c=st.columns(3)
    if a.button("Start / resume",disabled=state.stream_state=="Running",type="primary"):
        state.stream_state="Running"
        state.stream_start=monotonic()
    if b.button("Pause",disabled=state.stream_state!="Running"):
        state.stream_elapsed+=monotonic()-state.stream_start
        state.stream_state="Paused"
    if c.button("Stop",disabled=state.stream_state=="Stopped"):
        state.stream_state="Stopped"
        state.stream_count=0
        state.stream_elapsed=0.
    @st.fragment(run_every=speed if state.stream_state=="Running" else None)
    def tick():
        if state.stream_state=="Running":
            row=fixtures.transactions(1,secrets.randbits(32))
            res,_=engine.predict(row,v,s["model"],s["threshold"],s["review"],s["high"])
            res["isFraud"]=row.isFraud
            db.store(res,v,s["model"],s["threshold"],"Simulated stream",s["alerts"])
            state.stream_count+=1
            if state.stream_count>=250:
                state.stream_state="Stopped"
                state.stream_count=0
                state.stream_elapsed=0.
                st.rerun()
        elapsed=state.stream_elapsed+(monotonic()-state.stream_start if state.stream_state=="Running" else 0)
        metrics([("Stream status",state.stream_state),("Session transactions",str(state.stream_count)),("Average rate",f"{state.stream_count/max(elapsed,1):.2f}/s")])
        hist=db.query("SELECT id,time,type,amount,score,action FROM transactions WHERE version=? AND source='Simulated stream' ORDER BY id DESC LIMIT 40",[v])
        if not hist.empty and hist.iloc[0].action=="Flag":
            st.warning(f"Flagged simulated transaction #{hist.iloc[0].id}")
        table(hist)
    tick()

