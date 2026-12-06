"""Local entry point for the Online Payment Fraud Detection System."""
from time import perf_counter
import streamlit as st

from src import database as db,engine,monitor
from views import cases,intelligence,operations,overview,scoring

st.set_page_config(page_title="Ledgerline | Online Payment Fraud Detection System",page_icon=":material/account_balance:",layout="wide")
START=perf_counter()
version=engine.active()


@st.cache_resource(show_spinner="Preparing local ledger…")
def initialize(version):
    db.initialize()
    db.seed(version)
    return True


initialize(version)
s=db.settings(version)
st.html("""<style>
:root{--ledger-teal:#087f70}
.block-container{max-width:1500px;padding-top:2.8rem;padding-bottom:3rem}
h1,h2,h3{letter-spacing:-.035em}h1{font-size:2.35rem!important;font-weight:730!important}
h3{font-size:1.2rem!important;letter-spacing:-.022em}
[data-testid="stMetric"]{border:1px solid rgba(129,151,147,.35);border-radius:12px;padding:.7rem 1rem;min-height:86px}
[data-testid="stMetricValue"]{font-size:1.55rem;font-weight:650}
[data-testid="stSidebar"]{border-right:1px solid rgba(99,141,132,.28)}
[data-testid="stSidebar"] .stPageLink a{border-radius:7px;padding:.28rem .6rem}
.brand{display:flex;gap:11px;align-items:center;margin:0 0 1rem;font-size:1.55rem;font-weight:750;letter-spacing:-.06em}
.brandmark{background:#07675d;color:white;border-radius:10px;padding:3px 10px;font-weight:800}
.navgroup{font-size:.67rem;text-transform:uppercase;letter-spacing:.13em;opacity:.66;font-weight:750;margin:.85rem 0 .1rem}
.summaryband{background:linear-gradient(112deg,#073f3d,#096556 80%,#0e7560);color:white;padding:1.2rem 1.55rem;border-radius:15px;margin:.25rem 0 .7rem}
.summaryband div{font-size:.75rem;letter-spacing:.12em;font-weight:650;color:#effbf6}
.summaryband strong{display:block;font-size:2.5rem;font-weight:650;letter-spacing:-.045em}
.summaryband p{margin:0;color:#d9f0e7;font-size:.85rem}
</style>""")
if s["compact"]:
    st.html("<style>.block-container{padding-top:1.5rem}[data-testid='stVerticalBlock']{gap:.55rem}</style>")
groups={
    "Workspace":[("Executive overview","dashboard",overview.overview),("Real-time prediction","bolt",scoring.prediction),
                 ("Batch detection","upload_file",scoring.batch_page),("Live monitoring","sensors",scoring.live),
                 ("Transaction ledger","receipt_long",cases.transactions),("Investigations","policy",cases.investigations)],
    "Intelligence":[("Fraud analytics","monitoring",intelligence.analytics),("Model laboratory","science",intelligence.model_lab),
                    ("Decision explanations","account_tree",intelligence.explain_page),("Drift monitoring","ssid_chart",intelligence.drift_page)],
    "System":[("Application performance","speed",operations.performance),("Settings","tune",operations.settings_page)]
}
pages={group:[st.Page(fn,title=name,icon=f":material/{icon}:",url_path=fn.__name__,default=fn==overview.overview)
              for name,icon,fn in entries] for group,entries in groups.items()}
page=st.navigation(pages,position="hidden")
with st.sidebar:
    st.html('<div class="brand"><span class="brandmark">L</span>Ledgerline</div>')
    for group,links in pages.items():
        st.html(f'<div class="navgroup">{group}</div>')
        for link in links:
            st.page_link(link)
    st.divider()
    st.caption("Online Payment Fraud Detection System")
    st.caption("● Local workspace · "+("Synthetic fixture" if version=="fixture" else "PaySim cloud models"))
if version=="fixture":
    st.caption("LOCAL WORKSPACE   /   SYNTHETIC FIXTURE")
else:
    manifest,_=engine.metadata(version)
    experiment="balance-free model" if manifest.get("feature_policy")=="paysim_no_balances" else "original balance-feature experiment"
    st.caption(f"PaySim simulation · {experiment} · {version[:8]} · Real-world performance is unmeasured.")
try:
    if page.title!="Live monitoring" and st.session_state.get("stream_state")=="Running":
        from time import monotonic
        st.session_state.stream_elapsed+=monotonic()-st.session_state.stream_start
        st.session_state.stream_state="Paused"
    page.run()
except Exception as exc:
    monitor.record("page",START,error=exc)
    st.error("This view could not finish loading. See Application performance for the recorded error.")
    raise
else:
    monitor.record("page",START)
    monitor.sample()

