from pathlib import Path
import pandas as pd
import streamlit as st
from genai_summary import generate_issue_summaries
from triage_app import ARTIFACTS_DIR

st.set_page_config(page_title="AI Summaries & QA", page_icon="🤖", layout="wide")
st.title("AI Summaries & QA")
st.caption("Short issue summaries. REVIEW means check manually (fallback mode).")

scored = st.session_state.get("scored_df")
if scored is not None and not scored.empty:
    checklist = generate_issue_summaries(scored, top_n=5, artifacts_dir=Path(ARTIFACTS_DIR))
    st.dataframe(checklist, use_container_width=True, hide_index=True)
else:
    p = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
    else:
        st.info("Load data on the **Home** page first.")