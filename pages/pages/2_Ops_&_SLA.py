import streamlit as st

st.set_page_config(page_title="Ops & SLA Impact", page_icon="⚡", layout="wide")
st.title("Ops & SLA Impact")
st.caption("Ops = team queue handling · SLA = reply deadline (High ≤ 15m, Medium ≤ 4h, Low ≤ 24h)")

scored = st.session_state.get("scored_df")
if scored is None or scored.empty:
    st.info("Load the sample CSV or upload a file on the **Home** page first.")
    st.stop()

s1, s2 = st.columns(2)
cutoff = s1.slider("Human-Review Confidence Cutoff (%)", 40, 90, 60, 5)
mins = s2.slider("Manual Triage Time (min / ticket)", 1.0, 10.0, 3.0, 0.5)

queue = ["Human Review" if c < cutoff else q for c, q in zip(scored["Confidence"], scored["Queue"])]
auto_cnt = sum(1 for q in queue if q == "Auto-Route")
hours_saved = (auto_cnt * mins) / 60.0

m1, m2, m3 = st.columns(3)
m1.metric("Auto-Routed", f"{auto_cnt:,}")
m2.metric("Hours Saved", f"{hours_saved:.1f} hrs")
m3.metric("Human Review", f"{len(scored) - auto_cnt:,}")