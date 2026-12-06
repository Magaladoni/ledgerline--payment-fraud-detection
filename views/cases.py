import pandas as pd
import streamlit as st
from src.batch import export_csv
from src import database as db
from src.features import TYPES
from .common import context, header, metrics, money, table


def case_detail(tx):
    row=db.query("SELECT * FROM transactions WHERE id=?",[int(tx)]).iloc[0]
    st.subheader(f"Transaction #{int(tx)}")
    metrics([("Amount",money(row.amount)),("Risk score",f"{row.score:.3f}"),("Action",row.action)])
    with st.expander("Transaction details"):
        st.json(row.to_json())
    outcomes=["Unknown","Genuine","Fraud"]
    current=0 if pd.isna(row.outcome) else int(row.outcome)+1
    statuses=["Flagged","Investigating","Reviewed","Closed"]
    with st.form(f"case_{tx}_{row.revision}"):
        a,b=st.columns(2)
        status=a.selectbox("Investigation status",statuses,index=statuses.index(row.status) if row.status in statuses else 1)
        outcome=b.selectbox("Confirmed outcome",outcomes,index=current)
        note=st.text_area("Investigator note",max_chars=1500)
        if st.form_submit_button("Save investigation",type="primary"):
            try:
                db.review(int(tx),int(row.revision),status,{"Unknown":None,"Genuine":0,"Fraud":1}[outcome],note)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if row.predicted and pd.notna(row.outcome) and row.outcome==0:
        st.info("Confirmed false positive.")
    st.markdown("**Investigation history**")
    table(db.query("SELECT time,status,body FROM notes WHERE tx_id=? ORDER BY id DESC",[int(tx)]))


def transactions():
    v,s=context()
    header("Transaction ledger","Search, filter and inspect stored decisions. Exports use the same filters as the table.")
    a,b,c=st.columns(3)
    tx=a.text_input("Transaction ID",placeholder="Exact ID")
    kind=b.selectbox("Transaction type",["All",*TYPES])
    status=c.selectbox("Review status",["All","New","Flagged","Investigating","Reviewed","Closed"])
    args=[v]
    sql="SELECT id,time,source,type,amount,model,version,predicted,score,risk,status,known,outcome FROM transactions WHERE version=?"
    if tx:
        if not tx.isdecimal() or len(tx)>18:
            st.warning("Enter a numeric transaction ID of up to 18 digits.")
            return
        sql+=" AND id=?"
        args.append(int(tx))
    if kind!="All":
        sql+=" AND type=?"
        args.append(kind)
    if status!="All":
        sql+=" AND status=?"
        args.append(status)
    frame=db.query(sql+" ORDER BY time DESC,id DESC LIMIT ?",[*args,int(s["export_rows"])])
    table(frame.head(100))
    st.caption(f"Preview up to 100 recent matches. Export limit {s['export_rows']:,} rows.")
    if len(frame):
        st.download_button("Export matches",export_csv(frame),"ledger.csv","text/csv")
        case_detail(st.selectbox("Inspect transaction",frame.id.tolist()))


def investigations():
    v,s=context()
    header("Investigation centre","Triage alerts, record evidence and resolve false positives.")
    status=st.selectbox("Alert queue",["Unresolved","Open","Investigating","Reviewed","Closed","All"])
    sql="""SELECT a.tx_id id,a.created,a.severity,a.status,t.type,t.amount,t.score,
        CASE WHEN t.outcome=0 AND t.predicted=1 THEN 'False positive' WHEN t.outcome=1 THEN 'Confirmed fraud' ELSE '' END finding
        FROM alerts a JOIN transactions t ON t.id=a.tx_id WHERE t.version=?"""
    args=[v]
    if status=="Unresolved":
        sql+=" AND a.status IN ('Open','Investigating')"
    elif status!="All":
        sql+=" AND a.status=?"
        args.append(status)
    frame=db.query(sql+" ORDER BY t.score DESC,a.created DESC LIMIT 100",args)
    table(frame)
    if len(frame):
        case_detail(st.selectbox("Investigate alert",frame.id.tolist()))

