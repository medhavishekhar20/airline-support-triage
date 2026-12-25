import streamlit as st
from ui_shared import apply_editorial_theme

st.set_page_config(page_title="SLA Simulator", page_icon="⏱️", layout="wide")
apply_editorial_theme()

st.markdown('<div class="desk-header"><div><div class="desk-kicker">Ops = Team Queue · SLA = Reply Deadline</div><h1 class="desk-title">SLA Simulator</h1></div></div>', unsafe_allow_html=True)
df = st.session_state.get("triage_df")
if df is None or df.empty:
    st.info("Load data on **Triage Desk** first.")
    st.stop()

c1, c2 = st.columns(2)
cutoff = c1.slider("Send to human if confidence below (%)", 40, 90, 60, 5)
mins = c2.slider("Manual minutes saved per auto-routed ticket", 1.0, 10.0, 3.0, 0.5)

queues = ["Human Review" if c < cutoff else q for c, q in zip(df["Confidence"], df["Queue"])]
auto = sum(1 for x in queues if x == "Auto-Route")

m1, m2, m3 = st.columns(3)
m1.metric("Auto-Routed", f"{auto:,}")
m2.metric("Human Review", f"{len(df) - auto:,}")
m3.metric("Hours Saved", f"{(auto * mins) / 60:.1f} hrs")