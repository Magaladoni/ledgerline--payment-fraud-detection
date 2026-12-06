import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import database as db, engine
from src.config import LABELS
from src.features import TYPES

TEAL="#00a88c"
ORANGE="#e78541"
BLUE="#517cbd"


def context():
    v=engine.active()
    return v,db.settings(v)


def header(title,description):
    st.title(title)
    st.caption(description)


def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value)


def money(n):
    return f"{n:,.2f}"


def chart(fig,height=310):
    fig.update_layout(height=height,margin=dict(l=10,r=12,t=12,b=28),font=dict(family="Inter, sans-serif",size=12),
        legend=dict(orientation="h",y=1.08),hovermode="closest")
    st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False,"scrollZoom":False})


def bars(labels,values,title,color=TEAL):
    fig=go.Figure(go.Bar(x=labels,y=values,marker_color=color))
    fig.update_yaxes(title=title,rangemode="tozero")
    chart(fig)


def table(frame,**kwargs):
    if frame.empty:
        st.info("No records match this view.")
    else:
        st.dataframe(frame,use_container_width=True,hide_index=True,**kwargs)


def options(version):
    return list(engine.metadata(version)[1]) if version!="fixture" else ["fixture"]


def model_controls(version,s,key):
    names=options(version)
    name=st.selectbox("Scoring model",names,index=names.index(s["model"]),format_func=LABELS.get,key=key+"_model")
    default=s["threshold"] if name==s["model"] else engine.metadata(version)[1][name]["threshold"]
    threshold=default
    if st.checkbox("Override flag threshold",key=f"{key}_override_{version}_{name}"):
        threshold=st.number_input("Flag threshold",0.,1.,float(default),.001,format="%.16f",
                                  key=f"{key}_t_{version}_{name}_{default!r}")
    else:
        st.caption(f"Flag threshold · {threshold!r}")
    return name,threshold


def inputs(prefix,version):
    a,b=st.columns(2)
    kind=a.selectbox("Transaction type",TYPES,key=prefix+"type")
    step=b.number_input("Simulation hour",1,1000000,24,key=prefix+"step")
    amount=st.number_input("Transaction amount",0.,1e12,1250.,key=prefix+"amount")
    if "oldbalanceOrg" not in engine.request_fields(version):
        return pd.DataFrame([dict(type=kind,step=step,amount=amount)])
    a,b=st.columns(2)
    orig=a.number_input("Origin opening balance",0.,1e12,10000.,key=prefix+"origin")
    dest=b.number_input("Destination opening balance",0.,1e12,3000.,key=prefix+"dest")
    return pd.DataFrame([dict(type=kind,step=step,amount=amount,oldbalanceOrg=orig,oldbalanceDest=dest)])


def show_explanation(row,v,name):
    terms,base,unit=engine.explain(row,v,name)
    terms=terms.sort_values(key=abs,ascending=False)
    st.caption(f"Starting value {base:.3f} in {unit}. Positive contributions raise this score. Negative contributions lower it.")
    frame=terms.rename("Contribution").rename_axis("Factor").reset_index()
    frame=frame[frame.Contribution.abs()>1e-8]
    if len(frame):
        fig=go.Figure(go.Bar(x=frame.Contribution,y=frame.Factor,orientation="h",
            marker_color=[ORANGE if x>0 else TEAL for x in frame.Contribution]))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title=unit)
        chart(fig,height=max(210,min(430,40*len(frame))))
    else:
        st.info("This decision equals the model's starting score.")
    st.caption("Contributions describe the scoring calculation. Investigators establish the outcome from independent evidence.")

