"""Benchmarks page: the 8 evaluation charts and issue summaries with quality checks."""
import html
from pathlib import Path

import streamlit as st

from ui_shared import BASE_DIR, CHARTS, apply_aurora_theme
from summary_engine import build_summaries, load_scored

st.set_page_config(page_title="Benchmarks | AeroTriage AI", page_icon="\U0001F4CA", layout="wide")
apply_aurora_theme()


def block(s: str) -> str:
    return "".join(line.strip() for line in s.strip().splitlines())


st.markdown(
    block("""
<div class="hero-box">
<div class="eyebrow">Benchmarks</div>
<h1>Benchmark &amp; Operations Audit</h1>
<p>Evaluation charts from the test set and a quality-checked summary of the top recurring issues.</p>
</div>
"""),
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["\U0001F4CA 8 Benchmark Charts", "\U0001F4CB Summary & Checks"])

# ---------------------------------------------------------------- charts
with tab1:
    cols = st.columns(2)
    for i, (fname, title) in enumerate(CHARTS):
        path = next((p for p in [Path(BASE_DIR) / fname, Path(BASE_DIR) / "charts" / fname] if p.exists()), None)
        with cols[i % 2]:
            st.markdown(f"**{html.escape(title)}**")
            if path is not None:
                st.image(str(path), use_container_width=True)
            else:
                st.info(f"{fname} not found.")

# ---------------------------------------------------------------- summaries
with tab2:
    top_n = st.slider("Issues to show", 3, 9, 8, key="bench_top_n")
    data = load_scored(None)
    if data is None:
        st.warning("No data found. Add `Tweets.csv` to the project folder, or open the AI Summaries page and upload it there.")
        st.stop()

    summ = build_summaries(data, top_n)
    if summ.empty:
        st.info("No complaints found in this data.")
        st.stop()

    checks = ["Relevance", "Factual grounding", "Clarity", "Evidence"]
    passed = (summ[checks] == "PASS").to_numpy().mean() * 100
    st.markdown(
        block(f"""
<div class="kpi-grid">
<div class="kpi"><div class="l">Tweets analysed</div><div class="v">{len(data):,}</div><div class="s">after removing duplicates</div></div>
<div class="kpi indigo"><div class="l">Issues summarised</div><div class="v">{len(summ)}</div><div class="s">top recurring</div></div>
<div class="kpi green"><div class="l">Checks passed</div><div class="v">{passed:.0f}%</div><div class="s">{len(summ) * len(checks)} automatic checks</div></div>
</div>
"""),
        unsafe_allow_html=True,
    )

    table = summ[["Issue", "Complaints", "Share %", "Mode", "Summary"] + checks]
    st.dataframe(
        table, use_container_width=True, hide_index=True,
        column_config={"Summary": st.column_config.TextColumn("Resolution summary", width="large")},
    )
    st.caption(
        "Relevance: the summary names the issue. Factual grounding: every number comes from the data. "
        "Clarity: short and a full sentence. Evidence: at least 30 cases and 3 example tweets."
    )
    st.download_button("\u2B07\uFE0F Download summaries (CSV)", table.to_csv(index=False).encode("utf-8"),
                       "issue_summaries.csv", "text/csv")