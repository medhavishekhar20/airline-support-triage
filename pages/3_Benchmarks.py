from pathlib import Path
import pandas as pd
import streamlit as st
from ui_shared import ARTIFACTS_DIR, BASE_DIR, CHARTS, apply_aurora_theme

st.set_page_config(page_title="Benchmarks | AeroTriage AI", page_icon="📊", layout="wide")
apply_aurora_theme()

st.markdown('<div class="hero-box"><div class="hero-badge">Results &amp; Checks</div><h1 class="hero-title">Benchmark &amp; Operations Audit</h1></div>', unsafe_allow_html=True)
tab_charts, tab_qa = st.tabs(["📊 8 Benchmark Charts", "📋 Resolution Summaries"])

with tab_charts:
    root = Path(BASE_DIR)
    cols = st.columns(2, gap="large")
    shown = 0
    for fname, title in CHARTS:
        img_path = root / fname
        if img_path.exists():
            with cols[shown % 2]:
                st.markdown(f"**{title}**")
                st.image(str(img_path), use_container_width=True)
            shown += 1

with tab_qa:
    df = st.session_state.get("triage_df")
    checklist_path = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
    if isinstance(df, pd.DataFrame) and not df.empty:
        tweets_analyzed = len(df)
        complaints = int((df["Sentiment"].astype(str).str.lower() == "negative").sum()) if "Sentiment" in df.columns else 0
        issued = int(df["Issue"].notna().sum()) if "Issue" in df.columns else tweets_analyzed
    elif checklist_path.exists():
        cdf = pd.read_csv(checklist_path)
        tweets_analyzed = int(cdf.iloc[0].get("Tweets Analyzed", len(cdf)))
        complaints = int(cdf.iloc[0].get("Complaints", 0))
        issued = int(cdf.iloc[0].get("Issued", 0))
    else:
        tweets_analyzed = complaints = issued = 0

    summary_table = pd.DataFrame([{
        "Tweets Analyzed": tweets_analyzed,
        "Complaints": complaints,
        "Issued": issued,
    }])
    st.dataframe(summary_table, use_container_width=True, hide_index=True)
