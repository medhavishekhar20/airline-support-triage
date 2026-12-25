from pathlib import Path
import pandas as pd
import streamlit as st
from genai_summary import generate_issue_summaries
from triage_app import ARTIFACTS_DIR, BASE_DIR
from ui_shared import CHARTS, apply_aurora_theme

st.set_page_config(page_title="Model Audit", page_icon="🧪", layout="wide")
apply_aurora_theme()

st.markdown(
    '<div class="aurora-hero"><div class="aurora-kicker">Benchmarks &amp; Grounded Summaries</div><h1 class="aurora-title">Model Audit</h1></div>',
    unsafe_allow_html=True,
)

t1, t2 = st.tabs(["📊 Benchmark Charts (8)", "🤖 AI Summaries & QA"])
with t1:
    root = Path(BASE_DIR)
    cols = st.columns(2)
    i = 0
    for fname, title in CHARTS:
        p = root / fname
        if p.exists():
            with cols[i % 2]:
                st.markdown(f"**{title}**")
                st.image(str(p), use_container_width=True)
            i += 1
with t2:
    df = st.session_state.get("triage_df")
    if df is not None and not df.empty:
        st.dataframe(generate_issue_summaries(df, top_n=5, artifacts_dir=Path(ARTIFACTS_DIR)), use_container_width=True, hide_index=True)
    else:
        p = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
        if p.exists():
            st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
        else:
            st.info("Load data on the **Home** page first.")