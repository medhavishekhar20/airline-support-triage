import matplotlib.pyplot as plt
import streamlit as st
from ui_shared import apply_aurora_theme

st.set_page_config(page_title="SLA Simulator", page_icon="⏱️", layout="wide")
apply_aurora_theme()

st.markdown(
    '<div class="aurora-hero"><div class="aurora-kicker">Ops = Team Queue · SLA = Reply Deadline</div><h1 class="aurora-title">SLA &amp; Time-Saved Simulator</h1></div>',
    unsafe_allow_html=True,
)

df = st.session_state.get("triage_df")
if df is None or df.empty:
    st.info("Load data on the **Home** page first.")
    st.stop()

c1, c2 = st.columns(2)
cutoff = c1.slider("Send to Human Review if confidence below (%)", 40, 90, 60, 5)
mins = c2.slider("Manual minutes saved per auto-routed ticket", 1.0, 10.0, 3.0, 0.5)

queues = ["Human Review" if c < cutoff else q for c, q in zip(df["Confidence"], df["Queue"])]
auto = sum(1 for x in queues if x == "Auto-Route")
human = len(df) - auto
hours = (auto * mins) / 60.0

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-glass mint"><div class="kpi-label">Auto-Routed</div><div class="kpi-val">{auto:,}</div><div class="kpi-sub">{(auto/len(df))*100:.1f}% of tickets</div></div>
        <div class="kpi-glass amber"><div class="kpi-label">Human Review</div><div class="kpi-val">{human:,}</div><div class="kpi-sub">Checked by staff</div></div>
        <div class="kpi-glass"><div class="kpi-label">Est. Hours Saved</div><div class="kpi-val">{hours:.1f} hrs</div><div class="kpi-sub">At {mins:.1f} min/ticket</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({"figure.facecolor": "#0f172a", "axes.facecolor": "#0f172a", "text.color": "#e2e8f0"})
g1, g2 = st.columns([1, 1.6], gap="large")
with g1:
    st.subheader("Routing Split")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.pie([auto, human], labels=["Auto-Route", "Human Review"], colors=["#34d399", "#fbbf24"], autopct="%1.1f%%", startangle=90, wedgeprops={"width": 0.42, "edgecolor": "#0f172a"})
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with g2:
    st.subheader("Urgent Escalation Preview (Lowest Confidence First)")
    esc = df[df["Urgency"] == "High"].sort_values("Confidence").head(8)
    st.dataframe(esc[["Source", "Issue", "SLA", "Confidence", "Message"]], use_container_width=True, hide_index=True)