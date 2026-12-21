import io
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from genai_summary import generate_issue_summaries
from triage_app import (
    ARTIFACTS_DIR,
    BASE_DIR,
    assign_urgency,
    clean_text,
    draft_reply,
    fingerprint_text,
    sla_target,
)

st.set_page_config(
    page_title="Customer Support & Feedback Triage",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STATIC_CHARTS = [
    ("1_sentiment_distribution.png", "Sentiment Distribution"),
    ("2_top_negative_issues.png", "Top Negative Issues"),
    ("3_urgency_breakdown.png", "Urgency Breakdown"),
    ("4_complaints_by_airline.png", "Complaints by Airline"),
    ("5_airline_issue_heatmap.png", "Airline × Issue Heatmap"),
    ("6_sentiment_confusion_matrix.png", "Sentiment Confusion Matrix"),
    ("7_top_tfidf_drivers.png", "Top TF-IDF Drivers"),
    ("8_queue_urgency_stacked.png", "Queue × Urgency Stacked"),
]

# --- Styled Hero, Upload Row & KPI Cards ---
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1240px; }
        .hero {
            background: linear-gradient(90deg, #0b132b 0%, #161b40 65%, #241b5e 100%);
            color: #f8fafc;
            padding: 1.75rem 2.25rem;
            border-radius: 18px;
            margin-bottom: 1.25rem;
        }
        .hero h1 { margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; }
        .hero p { margin: 0.45rem 0 0; color: #cbd5e1; font-size: 0.98rem; }
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.9rem;
            margin: 1rem 0 1.25rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
            font-weight: 600;
        }
        .kpi-val {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.2rem;
        }
        .chart-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.9rem;
        }
        div[data-testid="stFileUploader"] section {
            border-radius: 14px;
            border: 1px solid #cbd5e1;
            background: #ffffff;
            padding: 0.75rem 1rem;
        }
        @media (max-width: 900px) { .kpi-row { grid-template-columns: repeat(2, 1fr); } }
    </style>
    <div class="hero">
        <h1>Customer Support &amp; Feedback Triage</h1>
        <p>Upload CSV, TXT, or PDF feedback for instant sentiment, issue routing, SLA priorities, and grounded AI summaries.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#e2e8f0",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#f1f5f9",
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)


@st.cache_resource
def load_pipelines():
    sent_path = Path(ARTIFACTS_DIR) / "sentiment_pipeline.joblib"
    reason_path = Path(ARTIFACTS_DIR) / "reason_pipeline.joblib"
    if not sent_path.exists():
        return None, None
    return (
        joblib.load(sent_path),
        joblib.load(reason_path) if reason_path.exists() else None,
    )


def extract_messages(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        text_col = next(
            (c for c in ["text", "message", "feedback", "review", "comment"] if c in df.columns),
            df.columns[0],
        )
        src_col = next(
            (c for c in ["airline", "brand", "company", "channel"] if c in df.columns),
            None,
        )
        out = pd.DataFrame({"Message": df[text_col].dropna().astype(str)})
        out["Source"] = df[src_col].astype(str) if src_col else "CSV Upload"
        return out

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        lines = [
            re.sub(r"\s+", " ", ln).strip()
            for page in reader.pages
            for ln in (page.extract_text() or "").splitlines()
            if len(re.sub(r"\s+", " ", ln).strip()) >= 12
        ]
        return pd.DataFrame({"Source": ["PDF Upload"] * len(lines), "Message": lines})

    lines = [ln.strip() for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    return pd.DataFrame({"Source": ["TXT Upload"] * len(lines), "Message": lines})


def score_dataframe(df: pd.DataFrame, sent_pipe, reason_pipe) -> pd.DataFrame:
    cleaned = df["Message"].apply(clean_text)
    preds = sent_pipe.predict(cleaned)
    confs = (
        sent_pipe.predict_proba(cleaned).max(axis=1)
        if hasattr(sent_pipe, "predict_proba")
        else [0.75] * len(df)
    )
    issues = [
        reason_pipe.predict([txt])[0]
        if (sent == "negative" and reason_pipe is not None)
        else ("None" if sent != "negative" else "Customer Service Issue")
        for sent, txt in zip(preds, cleaned)
    ]
    urgencies = [assign_urgency(s, r, m) for s, r, m in zip(preds, issues, df["Message"])]
    queues = [
        "Human Review"
        if (
            c < 0.60
            or (s == "negative" and r == "Can't Tell")
            or (s != "negative" and u in {"High", "Medium"})
        )
        else "Auto-Route"
        for c, s, r, u in zip(confs, preds, issues, urgencies)
    ]
    fps = df["Message"].apply(fingerprint_text)

    result = df.copy()
    result["Sentiment"] = preds
    result["Issue"] = issues
    result["Urgency"] = urgencies
    result["SLA"] = [sla_target(u) for u in urgencies]
    result["Confidence"] = [round(float(c) * 100, 1) for c in confs]
    result["Queue"] = queues
    result["Repeats"] = fps.map(fps.value_counts())
    result["Action"] = [
        draft_reply(a, s, r, u)
        for a, s, r, u in zip(result["Source"], preds, issues, urgencies)
    ]
    return result


def render_live_charts(df: pd.DataFrame) -> None:
    palette = {"negative": "#e11d48", "neutral": "#64748b", "positive": "#10b981"}
    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=(5.8, 3.1))
        vc = df["Sentiment"].value_counts()
        colors = [palette.get(k, "#4f46e5") for k in vc.index]
        ax.bar(vc.index, vc.values, color=colors, width=0.55)
        ax.set_title("Sentiment Mix", fontweight="bold", loc="left", pad=10)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(5.8, 3.1))
        order = ["High", "Medium", "Low"]
        uv = df["Urgency"].value_counts().reindex(order).fillna(0)
        ax.bar(uv.index, uv.values, color=["#dc2626", "#f59e0b", "#3b82f6"], width=0.55)
        ax.set_title("Urgency Levels", fontweight="bold", loc="left", pad=10)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots(figsize=(5.8, 3.1))
        neg = df[df["Sentiment"] == "negative"]["Issue"].value_counts().head(6).sort_values()
        if not neg.empty:
            ax.barh(neg.index, neg.values, color="#4f46e5", height=0.58)
            ax.set_title("Top Negative Issues", fontweight="bold", loc="left", pad=10)
        else:
            ax.text(0.5, 0.5, "No negative issues", ha="center", va="center", color="#64748b")
            ax.axis("off")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c4:
        fig, ax = plt.subplots(figsize=(5.8, 3.1))
        ct = pd.crosstab(df["Queue"], df["Urgency"])
        if not ct.empty:
            ct.plot(kind="bar", stacked=True, ax=ax, color=["#dc2626", "#3b82f6", "#f59e0b"])
            ax.set_title("Queue × Urgency", fontweight="bold", loc="left", pad=10)
            ax.set_xlabel("")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.axis("off")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def render_static_dashboard() -> None:
    root = Path(BASE_DIR)
    shown = 0
    cols = st.columns(2)
    for filename, title in STATIC_CHARTS:
        img_path = root / filename
        if img_path.exists():
            with cols[shown % 2]:
                st.markdown('<div class="chart-card">', unsafe_allow_html=True)
                st.image(str(img_path), caption=title, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            shown += 1
    if shown == 0:
        st.info("No saved PNG charts found in the project root.")


sent_pipe, reason_pipe = load_pipelines()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` once.")
    st.stop()

up_col, msg_col = st.columns([1.35, 1], vertical_alignment="bottom")
with up_col:
    uploaded = st.file_uploader(
        "Upload feedback file",
        type=["csv", "txt", "pdf"],
        label_visibility="collapsed",
    )
with msg_col:
    sample_msg = st.text_input(
        "Or test one message",
        placeholder="e.g., Flight cancelled and bags missing for 2 days",
    )

source_df = (
    extract_messages(uploaded)
    if uploaded is not None
    else (
        pd.DataFrame({"Source": ["Quick Test"], "Message": [sample_msg.strip()]})
        if sample_msg.strip()
        else None
    )
)

if source_df is None or source_df.empty:
    st.info("Drop a **CSV**, **TXT**, or **PDF** above—or type a single message—to start triaging.")
    tab_bench, tab_saved_ai = st.tabs(["Benchmark Dashboard (8 Charts)", "Saved AI Checklist"])
    with tab_bench:
        render_static_dashboard()
    with tab_saved_ai:
        checklist_path = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
        if checklist_path.exists():
            st.dataframe(pd.read_csv(checklist_path), use_container_width=True, hide_index=True)
        else:
            st.info("Upload a file or test a message above to generate the AI summary checklist.")
    st.stop()

scored = score_dataframe(source_df, sent_pipe, reason_pipe)

f1, f2, f3, q_col = st.columns([1, 1, 1, 1.4])
sel_sent = f1.multiselect(
    "Sentiment",
    sorted(scored["Sentiment"].unique()),
    default=sorted(scored["Sentiment"].unique()),
)
sel_urg = f2.multiselect(
    "Urgency",
    sorted(scored["Urgency"].unique()),
    default=sorted(scored["Urgency"].unique()),
)
sel_q = f3.multiselect(
    "Queue",
    sorted(scored["Queue"].unique()),
    default=sorted(scored["Queue"].unique()),
)
search = q_col.text_input("Search", placeholder="Keyword or issue").strip().lower()

filtered = scored[
    scored["Sentiment"].isin(sel_sent)
    & scored["Urgency"].isin(sel_urg)
    & scored["Queue"].isin(sel_q)
].copy()
if search:
    filtered = filtered[
        filtered["Message"].str.lower().str.contains(search, na=False)
        | filtered["Issue"].str.lower().str.contains(search, na=False)
    ]

high_pct = f"{(filtered['Urgency'] == 'High').mean() * 100:.1f}%" if len(filtered) else "0.0%"
rev_pct = f"{(filtered['Queue'] == 'Human Review').mean() * 100:.1f}%" if len(filtered) else "0.0%"
avg_conf = f"{filtered['Confidence'].mean():.1f}%" if len(filtered) else "0.0%"

st.markdown(
    f"""
    <div class="kpi-row">
        <div class="kpi-card"><div class="kpi-label">Messages</div><div class="kpi-val">{len(filtered):,}</div></div>
        <div class="kpi-card"><div class="kpi-label">High Urgency</div><div class="kpi-val">{high_pct}</div></div>
        <div class="kpi-card"><div class="kpi-label">Human Review</div><div class="kpi-val">{rev_pct}</div></div>
        <div class="kpi-card"><div class="kpi-label">Avg Confidence</div><div class="kpi-val">{avg_conf}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No rows match these filters.")
    st.stop()

tab_live, tab_bench, tab_tickets, tab_ai = st.tabs(
    ["Live Upload Charts", "Benchmark Dashboard (8 Charts)", "Scored Tickets", "AI Summaries & QA"]
)

with tab_live:
    render_live_charts(filtered)

with tab_bench:
    render_static_dashboard()

with tab_tickets:
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Export CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="triage_results.csv",
        mime="text/csv",
    )

with tab_ai:
    checklist = generate_issue_summaries(filtered, top_n=5, artifacts_dir=Path(ARTIFACTS_DIR))
    st.dataframe(checklist, use_container_width=True, hide_index=True)