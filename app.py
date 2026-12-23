import io
import json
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

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background: #f8fafc; }
        .block-container { padding-top: 1.35rem; padding-bottom: 3rem; max-width: 1280px; }

        /* Hero */
        .hero {
            background: linear-gradient(120deg, #090d1e 0%, #171c44 58%, #312e81 100%);
            color: #f8fafc;
            padding: 1.85rem 2.25rem;
            border-radius: 20px;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 30px -12px rgba(15, 23, 42, 0.35);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #c7d2fe;
            background: rgba(99, 102, 241, 0.22);
            border: 1px solid rgba(165, 180, 252, 0.3);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero h1 { margin: 0; font-size: 2.05rem; font-weight: 700; letter-spacing: -0.025em; color: #ffffff; }
        .hero p { margin: 0.45rem 0 0; color: #cbd5e1; font-size: 0.98rem; max-width: 780px; }

        /* Uploader */
        div[data-testid="stFileUploader"] section {
            border-radius: 14px !important;
            border: 1.5px dashed #cbd5e1 !important;
            background: #ffffff !important;
            padding: 0.65rem 1rem !important;
        }
        div[data-testid="stFileUploader"] section:hover {
            border-color: #4f46e5 !important;
        }

        /* Multiselect tags (fix cramped pills) */
        span[data-baseweb="tag"] {
            background-color: #eef2ff !important;
            color: #312e81 !important;
            border: 1px solid #c7d2fe !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.1rem 0.35rem !important;
            max-width: 100% !important;
        }
        span[data-baseweb="tag"] span { color: #312e81 !important; }

        /* KPI Grid */
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            margin: 1.05rem 0 1.25rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 3px solid #4f46e5;
            border-radius: 14px;
            padding: 1rem 1.25rem;
            box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.08);
        }
        .kpi-card.warn { border-top-color: #e11d48; }
        .kpi-card.amber { border-top-color: #d97706; }
        .kpi-card.ok { border-top-color: #059669; }
        .kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
        }
        .kpi-val {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.25rem;
            letter-spacing: -0.02em;
        }
        .kpi-sub { font-size: 0.78rem; color: #64748b; margin-top: 0.15rem; }

        /* Benchmark strip */
        .bench-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.25rem 0 1.15rem;
        }
        .bench-chip {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            color: #334155;
            font-size: 0.8rem;
            font-weight: 500;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
        }
        .bench-chip strong { color: #0f172a; }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 0.65rem 1.05rem !important;
        }
        @media (max-width: 900px) { .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    </style>
    <div class="hero">
        <div class="hero-badge">NLP + GenAI Portfolio Project</div>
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
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.family": "sans-serif",
        "font.size": 9.5,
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


def load_benchmark_summary() -> dict:
    p = Path(ARTIFACTS_DIR) / "run_summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def extract_messages(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        text_candidates = [
            "text", "message", "feedback", "review", "comment", "content", "body", "ticket_text",
        ]
        source_candidates = [
            "airline", "brand", "company", "channel", "category", "source",
        ]
        col_lookup = {col.lower(): col for col in df.columns}
        text_col = next((col_lookup[c] for c in text_candidates if c.lower() in col_lookup), None)
        if text_col is None:
            text_col = st.selectbox("Select the feedback/text column", df.columns, key="kaggle_text_col")

        source_col = next((col_lookup[c] for c in source_candidates if c.lower() in col_lookup), None)
        source_series = (
            df[source_col].fillna("Uploaded").astype(str)
            if source_col
            else pd.Series(["Uploaded"] * len(df), index=df.index)
        )
        out = pd.DataFrame({"Source": source_series, "Message": df[text_col].astype(str)})
        out = out.dropna(subset=["Message"])
        out["Message"] = out["Message"].str.strip()
        return out[out["Message"] != ""].reset_index(drop=True)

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


def _label_bars(ax, horizontal=False):
    for p in ax.patches:
        if horizontal:
            w = p.get_width()
            if w > 0:
                ax.text(w + ax.get_xlim()[1] * 0.015, p.get_y() + p.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.5, color="#334155", fontweight="bold")
        else:
            h = p.get_height()
            if h > 0:
                ax.text(p.get_x() + p.get_width() / 2, h + ax.get_ylim()[1] * 0.02, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, color="#334155", fontweight="bold")


def render_live_charts(df: pd.DataFrame) -> None:
    palette = {"negative": "#e11d48", "neutral": "#64748b", "positive": "#10b981"}
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6, 3.2))
            vc = df["Sentiment"].value_counts()
            bars = ax.bar(vc.index, vc.values, color=[palette.get(k, "#4f46e5") for k in vc.index], width=0.52)
            ax.set_ylim(0, max(vc.values.max() * 1.18, 1))
            ax.set_yticks([])
            ax.set_title("Sentiment Mix", fontweight="bold", loc="left", pad=10, color="#0f172a")
            _label_bars(ax)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c2:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6, 3.2))
            order = ["High", "Medium", "Low"]
            uv = df["Urgency"].value_counts().reindex(order).fillna(0)
            ax.bar(uv.index, uv.values, color=["#dc2626", "#f59e0b", "#3b82f6"], width=0.52)
            ax.set_ylim(0, max(float(uv.max()) * 1.18, 1))
            ax.set_yticks([])
            ax.set_title("Urgency Levels", fontweight="bold", loc="left", pad=10, color="#0f172a")
            _label_bars(ax)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6, 3.2))
            neg = df[df["Sentiment"] == "negative"]["Issue"].value_counts().head(6).sort_values()
            if not neg.empty:
                ax.barh(neg.index, neg.values, color="#4f46e5", height=0.58)
                ax.set_xlim(0, max(neg.values.max() * 1.2, 1))
                ax.set_xticks([])
                ax.set_title("Top Negative Issues", fontweight="bold", loc="left", pad=10, color="#0f172a")
                _label_bars(ax, horizontal=True)
            else:
                ax.text(0.5, 0.5, "No negative issues in selection", ha="center", va="center", color="#64748b")
                ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c4:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ct = pd.crosstab(df["Queue"], df["Urgency"])
            if not ct.empty:
                ct.plot(kind="bar", stacked=True, ax=ax, color=["#dc2626", "#3b82f6", "#f59e0b"], width=0.52)
                ax.set_title("Queue × Urgency", fontweight="bold", loc="left", pad=10, color="#0f172a")
                ax.set_xlabel("")
                ax.tick_params(axis="x", rotation=0)
                ax.legend(frameon=False, fontsize=8.5, loc="upper right")
            else:
                ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


def render_static_dashboard() -> None:
    root = Path(BASE_DIR)
    shown = 0
    cols = st.columns(2, gap="medium")
    for filename, title in STATIC_CHARTS:
        img_path = root / filename
        if img_path.exists():
            with cols[shown % 2]:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.image(str(img_path), width="stretch")
            shown += 1
    if shown == 0:
        st.info("No saved PNG charts found in the project root.")


sent_pipe, reason_pipe = load_pipelines()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` once.")
    st.stop()

summary = load_benchmark_summary()
st.markdown(
    """
    <div class="bench-strip">
        <div class="bench-chip">Baseline: <strong>62.67%</strong></div>
        <div class="bench-chip">Linear SVC: <strong>78.86%</strong> (F1 0.73)</div>
        <div class="bench-chip">LogReg: <strong>78.35%</strong> (F1 0.74)</div>
        <div class="bench-chip">SLA: <strong>High &lt;15m · Med &lt;4h · Low &lt;24h</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

up_col, msg_col = st.columns([1.3, 1], vertical_alignment="center", gap="medium")
with up_col:
    uploaded = st.file_uploader("Upload feedback file", type=["csv", "txt", "pdf"], label_visibility="collapsed")
with msg_col:
    sample_msg = st.text_input("Or test one message", placeholder="e.g., Flight cancelled and bags missing for 2 days")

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
    st.info("Upload a **CSV**, **TXT**, or **PDF** (or type a single message) to score live tickets—or inspect the baseline benchmark below.")
    tab_bench, tab_saved_ai = st.tabs(["📊 Benchmark Dashboard (8 Charts)", "🤖 Saved AI Checklist"])
    with tab_bench:
        render_static_dashboard()
    with tab_saved_ai:
        checklist_path = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
        if checklist_path.exists():
            st.dataframe(pd.read_csv(checklist_path), width="stretch", hide_index=True)
        else:
            st.info("Upload a file or test a message above to generate the AI summary checklist.")
    st.stop()

scored = score_dataframe(source_df, sent_pipe, reason_pipe)

f1, f2, f3, q_col = st.columns([1.15, 1.15, 1.15, 1.35], gap="small")
sel_sent = f1.multiselect("Sentiment", sorted(scored["Sentiment"].unique()), default=sorted(scored["Sentiment"].unique()))
sel_urg = f2.multiselect("Urgency", sorted(scored["Urgency"].unique()), default=sorted(scored["Urgency"].unique()))
sel_q = f3.multiselect("Queue", sorted(scored["Queue"].unique()), default=sorted(scored["Queue"].unique()))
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
        <div class="kpi-card"><div class="kpi-label">Messages Triaged</div><div class="kpi-val">{len(filtered):,}</div><div class="kpi-sub">Active filtered view</div></div>
        <div class="kpi-card warn"><div class="kpi-label">High Urgency</div><div class="kpi-val">{high_pct}</div><div class="kpi-sub">Immediate SLA queue</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Human Review</div><div class="kpi-val">{rev_pct}</div><div class="kpi-sub">Low-conf / guardrail</div></div>
        <div class="kpi-card ok"><div class="kpi-label">Avg Confidence</div><div class="kpi-val">{avg_conf}</div><div class="kpi-sub">Sentiment classifier</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No rows match these filters.")
    st.stop()

tab_live, tab_bench, tab_tickets, tab_ai = st.tabs(
    ["📈 Live Upload Charts", "📊 Benchmark Dashboard (8 Charts)", "🎫 Scored Tickets", "🤖 AI Summaries & QA"]
)

with tab_live:
    render_live_charts(filtered)

with tab_bench:
    render_static_dashboard()

with tab_tickets:
    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%.1f%%"),
            "Repeats": st.column_config.NumberColumn("Repeats", format="%d"),
        },
    )
    st.download_button(
        "Download Scored CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="triage_results.csv",
        mime="text/csv",
    )

with tab_ai:
    checklist = generate_issue_summaries(filtered, top_n=5, artifacts_dir=Path(ARTIFACTS_DIR))
    st.dataframe(checklist, width="stretch", hide_index=True)