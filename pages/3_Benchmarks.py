from pathlib import Path
import pandas as pd
import streamlit as st

from ui_shared import ARTIFACTS_DIR, BASE_DIR, CHARTS, apply_aurora_theme

st.set_page_config(page_title="Charts & Summary | AeroTriage AI", page_icon="📊", layout="wide")
apply_aurora_theme()

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">Results &amp; Checks</div>
        <h1 class="hero-title">Benchmark &amp; Operations Audit</h1>
        <p class="hero-sub">Visual charts from our test set and a quick summary of sorted messages.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_charts, tab_qa = st.tabs([
    "📊 8 Benchmark Charts",
    "📋 Summary & Checks",
])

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
    if shown == 0:
        st.info("No chart images were found in the project folder.")

with tab_qa:
    checklist_path = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
    df = st.session_state.get("triage_df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        topic_col = "Issue" if "Issue" in df.columns else ("Category" if "Category" in df.columns else None)
        speed_col = "Urgency" if "Urgency" in df.columns else ("Priority" if "Priority" in df.columns else None)
        if topic_col and speed_col:
            summary = (
                df.groupby([topic_col, speed_col], dropna=False)
                .size()
                .reset_index(name="Messages")
                .sort_values("Messages", ascending=False)
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)
        else:
            st.dataframe(df.head(25), use_container_width=True, hide_index=True)
    elif checklist_path.exists():
        st.dataframe(pd.read_csv(checklist_path), use_container_width=True, hide_index=True)
    else:
        st.info("Load messages on the first page to see a live count here.")