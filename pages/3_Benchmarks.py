from pathlib import Path
import streamlit as st
from triage_app import BASE_DIR

st.set_page_config(page_title="Benchmarks", page_icon="📊", layout="wide")
st.title("Benchmark Dashboard (8 Charts)")

CHARTS = [
    ("1_sentiment_distribution.png", "Sentiment Distribution"),
    ("2_top_negative_issues.png", "Top Negative Issues"),
    ("3_urgency_breakdown.png", "Urgency Breakdown"),
    ("4_complaints_by_airline.png", "Complaints by Airline"),
    ("5_airline_issue_heatmap.png", "Airline × Issue Heatmap"),
    ("6_sentiment_confusion_matrix.png", "Confusion Matrix"),
    ("7_top_tfidf_drivers.png", "Top TF-IDF Drivers"),
    ("8_queue_urgency_stacked.png", "Queue × Urgency"),
]

root = Path(BASE_DIR)
cols = st.columns(2)
idx = 0
for fname, title in CHARTS:
    p = root / fname
    if p.exists():
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.image(str(p), use_container_width=True)
        idx += 1