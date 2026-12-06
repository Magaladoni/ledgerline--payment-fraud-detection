from time import monotonic,perf_counter
import pandas as pd
import streamlit as st
from src import database as db, engine, fixtures, monitor
from src.config import LABELS
from .common import TEAL, context, header, metrics, options, table


def performance():
    v,s=context()
    header("Application performance","Measured telemetry from this Python process and the host operating system.")
    a,b=st.columns(2)
    if a.button("Refresh measurements",icon=":material/refresh:"):
        pass
    if b.button("Benchmark 32 predictions"):
        rows=fixtures.transactions(32)
        start=perf_counter()
        for i in range(len(rows)):
            engine.predict(rows.iloc[i:i+1],v,s["model"],s["threshold"],s["review"],s["high"])
        st.success(f"32 individual predictions in {(perf_counter()-start)*1000:.1f} ms using {LABELS[s['model']]}.")
    events,samples,counts,durations=monitor.sample()
    latest=samples[-1]
    metrics([("Host CPU",f"{latest['cpu']:.1f}%"),("Host RAM",f"{latest['ram']:.1f}%"),
             ("Process RSS",f"{latest['process_mb']:.1f} MiB"),("Process uptime",f"{(monotonic()-monitor.START)/60:.1f} min")])
    if latest["ram"]>=80:
        st.warning("Host RAM exceeds the 80% development target.")
    e=pd.DataFrame(events)
    pred=e[(e.kind=="prediction")&e.ok] if len(e) else e
    rows=counts.get("prediction",0)
    metrics([("Scored rows",str(rows)),("Failed prediction rows",str(counts.get("prediction_failed",0))),
        ("Rejected batch rows",str(counts.get("validation_failed",0))),("Lifetime throughput",f"{rows/max(monotonic()-monitor.START,1):.2f} rows/s")])
    st.caption("Throughput includes idle time. Latencies measure calls including preprocessing. Seed, manual, simulated, batch and benchmark predictions share these counters.")
    if len(e):
        stats=e[e.ok].groupby("kind").ms.agg(["count","mean","max"]).reset_index()
        st.subheader("Operation timings")
        table(stats.rename(columns={"kind":"Operation","count":"Calls","mean":"Mean ms","max":"Max ms"}))
        if len(stats):
            worst=stats.loc[stats["mean"].idxmax()]
            st.caption(f"Highest observed mean duration: {worst['kind']} ({worst['mean']:.2f} ms). Page timing covers server-side rendering through the previous rerun.")
    if len(pred):
        metrics([(f"P{p} call latency",f"{pred.ms.quantile(p/100):.2f} ms" if len(pred)>=minimum else f"Needs {minimum} calls") for p,minimum in [(50,5),(95,20),(99,100)]])
        st.subheader("Prediction latency · ms")
        st.line_chart(pred.set_index("time").ms,color=TEAL)
    st.subheader("Host utilization · percent")
    st.line_chart(pd.DataFrame(samples).set_index("time")[["cpu","ram"]])
    st.caption("Samples accumulate during dashboard reruns. Up to 240 resource samples and 2,000 operation timings are retained in memory. Model load timing appears on the first cloud-model load.")
    st.subheader("Recent application errors")
    table(pd.DataFrame(monitor.error_tail()))


def settings_page():
    v,s=context()
    m,report=engine.metadata(v)
    header("Settings","Manage scoring policy and local workspace preferences for this model version.")
    name=st.selectbox("Active model",options(v),index=options(v).index(s["model"]),format_func=LABELS.get)
    default=s["threshold"] if name==s["model"] else report[name]["threshold"]
    with st.form("settings_"+name):
        threshold=st.number_input("Classification threshold",0.,1.,float(default),.001,format="%.16f")
        a,b=st.columns(2)
        review=a.number_input("Elevated-risk cutoff",0.,1.,float(s["review"]),.01)
        high=b.number_input("High-risk cutoff",0.,1.,float(s["high"]),.01)
        alerts=st.checkbox("Create alerts for flagged predictions",s["alerts"])
        speed=st.slider("Default simulation interval (seconds)",1,10,int(s["speed"]))
        export=st.select_slider("Maximum ledger export rows",[100,500,1000,5000],value=s["export_rows"])
        compact=st.checkbox("Compact dashboard spacing",s["compact"])
        if st.form_submit_button("Save settings",type="primary"):
            if review>=high:
                st.error("The high-risk cutoff must exceed the elevated-risk cutoff.")
            else:
                db.save_settings(v,dict(model=name,threshold=threshold,review=review,high=high,alerts=alerts,speed=speed,export_rows=export,compact=compact))
                st.success("Preferences saved.")
    st.subheader("Workspace information")
    st.write(f"Database · {db.DB.name} · {db.DB.stat().st_size/1048576:.2f} MiB (main file)")
    st.json(m,expanded=False)
    st.caption("Use Streamlit's toolbar settings to switch between light and dark appearance.")

