import io
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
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

PRESET_MESSAGES = {
    "Disruption + Lost Bag": "Flight cancelled overnight and my checked bags have been missing for 48 hours.",
    "Sarcasm / Edge Case": "Oh great, another 4-hour tarmac delay with zero updates. Truly unforgettable service.",
    "Positive Feedback": "Smooth check-in, polite crew, and landed 15 minutes early today. Thank you!",
}

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background: #f8fafc; }
        .block-container { padding-top: 1.35rem; padding-bottom: 3rem; max-width: 1280px; }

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
        .hero p { margin: 0.45rem 0 0; color: #cbd5e1; font-size: 0.98rem; max-width: 820px; }

        div[data-testid="stFileUploader"] section {
            border-radius: 14px !important;
            border: 1.5px dashed #cbd5e1 !important;
            background: #ffffff !important;
            padding: 0.65rem 1rem !important;
        }
        div[data-testid="stFileUploader"] section:hover { border-color: #4f46e5 !important; }

        span[data-baseweb="tag"] {
            background-color: #eef2ff !important;
            color: #312e81 !important;
            border: 1px solid #c7d2fe !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        span[data-baseweb="tag"] span { color: #312e81 !important; }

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
        .kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b; font-weight: 700; }
        .kpi-val { font-size: 1.7rem; font-weight: 700; color: #0f172a; margin-top: 0.25rem; letter-spacing: -0.02em; }
        .kpi-sub { font-size: 0.78rem; color: #64748b; margin-top: 0.15rem; }

        .bench-strip { display: flex; flex-wrap: wrap; gap: 0.55rem; margin: 0.25rem 0 1.15rem; }
        .bench-chip {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            color: #334155;
            font-size: 0.8rem;
            font-weight: 500;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
        }
        .bench-chip.accent { background: #eef2ff; border-color: #c7d2fe; color: #312e81; font-weight: 600; }
        .bench-chip strong { color: #0f172a; }

        .mini-note {
            color: #64748b;
            font-size: 0.83rem;
            margin: -0.2rem 0 0.75rem;
        }

        .driver-pill {
            display: inline-block;
            background: #f1f5f9;
            border: 1px solid #cbd5e1;
            color: #0f172a;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 8px;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        button[data-baseweb="tab"] { font-weight: 600 !important; font-size: 0.92rem !important; padding: 0.65rem 1.05rem !important; }
        @media (max-width: 900px) { .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    </style>
    <div class="hero">
        <div class="hero-badge">NLP + GenAI Portfolio Project · Priority Sorting &amp; Reply Deadlines</div>
        <h1>Customer Support &amp; Feedback Triage</h1>
        <p>Sorts customer feedback by mood, problem, and reply deadline (SLA) — and flags unsure cases for a human.</p>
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


def compute_confidences(pipe, texts: pd.Series) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(texts)
        return np.asarray(probs).max(axis=1)
    if hasattr(pipe, "decision_function"):
        scores = np.asarray(pipe.decision_function(texts))
        if scores.ndim == 1:
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -15, 15)))
            return np.maximum(probs, 1.0 - probs)
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_s = np.exp(np.clip(shifted, -15, 0))
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        return probs.max(axis=1)
    return np.full(len(texts), 0.75)


def extract_top_drivers(pipe, text: str, top_k: int = 5) -> list[tuple[str, float]]:
    try:
        vec = None
        clf = pipe
        if hasattr(pipe, "named_steps"):
            for step in pipe.named_steps.values():
                if hasattr(step, "get_feature_names_out"):
                    vec = step
                if hasattr(step, "coef_"):
                    clf = step
        if vec is None or not hasattr(clf, "coef_"):
            return []
        cleaned = clean_text(text)
        x = vec.transform([cleaned])
        pred_label = pipe.predict([cleaned])[0]
        classes = list(getattr(clf, "classes_", []))
        if pred_label not in classes:
            return []
        idx = classes.index(pred_label)
        coef = clf.coef_[idx] if clf.coef_.ndim > 1 else clf.coef_[0]
        nz = x.nonzero()[1]
        if len(nz) == 0:
            return []
        names = vec.get_feature_names_out()
        scored_terms = [(str(names[i]), float(x[0, i] * coef[i])) for i in nz]
        scored_terms.sort(key=lambda t: t[1], reverse=True)
        return scored_terms[:top_k]
    except Exception:
        return []


def extract_messages_from_bytes(name: str, raw: bytes) -> pd.DataFrame:
    lower = name.lower()
    if lower.endswith(".csv"):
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

    if lower.endswith(".pdf"):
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


def score_dataframe(
    df: pd.DataFrame, sent_pipe, reason_pipe, conf_cutoff: float = 0.60
) -> pd.DataFrame:
    cleaned = df["Message"].apply(clean_text)
    preds = sent_pipe.predict(cleaned)
    confs = compute_confidences(sent_pipe, cleaned)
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
            c < conf_cutoff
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
            st.markdown("**Sentiment Mix**")
            fig, ax = plt.subplots(figsize=(6, 3.0))
            vc = df["Sentiment"].value_counts()
            ax.bar(vc.index, vc.values, color=[palette.get(k, "#4f46e5") for k in vc.index], width=0.52)
            ax.set_ylim(0, max(float(vc.max()) * 1.18, 1))
            ax.set_yticks([])
            _label_bars(ax)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c2:
        with st.container(border=True):
            st.markdown("**Urgency Levels**")
            fig, ax = plt.subplots(figsize=(6, 3.0))
            order = ["High", "Medium", "Low"]
            uv = df["Urgency"].value_counts().reindex(order).fillna(0)
            ax.bar(uv.index, uv.values, color=["#dc2626", "#f59e0b", "#3b82f6"], width=0.52)
            ax.set_ylim(0, max(float(uv.max()) * 1.18, 1))
            ax.set_yticks([])
            _label_bars(ax)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown("**Top Negative Issues**")
            fig, ax = plt.subplots(figsize=(6, 3.0))
            neg = df[df["Sentiment"] == "negative"]["Issue"].value_counts().head(6).sort_values()
            if not neg.empty:
                ax.barh(neg.index, neg.values, color="#4f46e5", height=0.58)
                ax.set_xlim(0, max(float(neg.max()) * 1.2, 1))
                ax.set_xticks([])
                _label_bars(ax, horizontal=True)
            else:
                ax.text(0.5, 0.5, "No negative issues in selection", ha="center", va="center", color="#64748b")
                ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c4:
        with st.container(border=True):
            st.markdown("**Queue × Urgency**")
            fig, ax = plt.subplots(figsize=(6, 3.0))
            ct = pd.crosstab(df["Queue"], df["Urgency"])
            if not ct.empty:
                ct.plot(kind="bar", stacked=True, ax=ax, color=["#dc2626", "#3b82f6", "#f59e0b"], width=0.52)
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


def find_sample_dataset() -> Path | None:
    candidates = [
        Path(BASE_DIR) / "data" / "samples" / "airline_tweets.csv",
        Path(BASE_DIR) / "Tweets.csv",
    ]
    return next((p for p in candidates if p.exists()), None)


def set_preset_message(msg: str) -> None:
    st.session_state.sample_msg = msg
    st.session_state.use_sample_csv = False


def load_sample_callback() -> None:
    st.session_state.use_sample_csv = True
    st.session_state.sample_msg = ""


def clear_sample_callback() -> None:
    st.session_state.use_sample_csv = False


sent_pipe, reason_pipe = load_pipelines()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` once.")
    st.stop()

summary = load_benchmark_summary()
base_acc = float(summary.get("baseline_acc", 62.67))
svc_acc = float(summary.get("linear_svc_acc", 78.86))
delta_acc = svc_acc - base_acc

st.markdown(
    f"""
    <div class="bench-strip">
        <div class="bench-chip accent">+{delta_acc:.2f}% vs Baseline</div>
        <div class="bench-chip">Baseline: <strong>{base_acc:.2f}%</strong></div>
        <div class="bench-chip">Linear SVC: <strong>{svc_acc:.2f}%</strong> (F1 0.73)</div>
        <div class="bench-chip">LogReg: <strong>78.35%</strong> (F1 0.74)</div>
        <div class="bench-chip">Reply target (SLA): <strong>High &lt;15m · Med &lt;4h · Low &lt;24h</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "sample_msg" not in st.session_state:
    st.session_state.sample_msg = ""
if "use_sample_csv" not in st.session_state:
    st.session_state.use_sample_csv = False

up_col, msg_col = st.columns([1.3, 1], vertical_alignment="center", gap="medium")
with up_col:
    uploaded = st.file_uploader("Upload feedback file", type=["csv", "txt", "pdf"], label_visibility="collapsed")
    sample_path = find_sample_dataset()
    btn_c1, btn_c2 = st.columns([1, 1])
    with btn_c1:
        st.button(
            "Load Sample Airline CSV",
            disabled=sample_path is None,
            use_container_width=True,
            on_click=load_sample_callback,
        )
    with btn_c2:
        if st.session_state.use_sample_csv:
            st.button(
                "Clear Sample",
                use_container_width=True,
                on_click=clear_sample_callback,
            )

with msg_col:
    sample_msg = st.text_input(
        "Or test one message",
        key="sample_msg",
        placeholder="e.g., Flight cancelled and bags missing for 2 days",
    )
    chip_cols = st.columns(len(PRESET_MESSAGES))
    for idx, (label, text) in enumerate(PRESET_MESSAGES.items()):
        chip_cols[idx].button(
            label,
            key=f"preset_{idx}",
            use_container_width=True,
            on_click=set_preset_message,
            args=(text,),
        )

is_single_message = uploaded is None and not st.session_state.use_sample_csv and bool(sample_msg.strip())

if uploaded is not None:
    source_df = extract_messages_from_bytes(uploaded.name, uploaded.getvalue())
elif st.session_state.use_sample_csv and sample_path is not None:
    source_df = extract_messages_from_bytes(sample_path.name, sample_path.read_bytes())
elif sample_msg.strip():
    source_df = pd.DataFrame({"Source": ["Quick Test"], "Message": [sample_msg.strip()]})
else:
    source_df = None

if source_df is None or source_df.empty:
    st.info("Upload a file, click **Load Sample Airline CSV**, or pick a test message above.")
    tab_bench, tab_saved_ai = st.tabs(["📊 Benchmark Dashboard (8 Charts)", "🤖 Saved AI Checklist"])
    with tab_bench:
        render_static_dashboard()
    with tab_saved_ai:
        checklist_path = Path(ARTIFACTS_DIR) / "summary_checklist.csv"
        if checklist_path.exists():
            st.dataframe(pd.read_csv(checklist_path), width="stretch", hide_index=True)
        else:
            st.info("Load a sample or upload a file above to generate the AI summary checklist.")
    st.stop()

with st.expander("Team Queue & Reply-Time Rules (Ops & SLA)", expanded=False):
    st.markdown('<div class="mini-note">Ops = team handling. SLA = reply deadline. Adjust rules to see live impact.</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    conf_cutoff = g1.slider("Human-Review Confidence Cutoff", min_value=0.40, max_value=0.90, value=0.60, step=0.05)
    mins_per_ticket = g2.slider("Est. Manual Triage Time (min/ticket)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)

scored = score_dataframe(source_df, sent_pipe, reason_pipe, conf_cutoff=conf_cutoff)

if is_single_message:
    row = scored.iloc[0]
    drivers = extract_top_drivers(sent_pipe, row["Message"], top_k=5)
    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentiment", str(row["Sentiment"]).title())
        m2.metric("Issue Category", str(row["Issue"]))
        m3.metric("Urgency & SLA", f"{row['Urgency']} · {row['SLA']}")
        m4.metric("Queue Routing", str(row["Queue"]), delta=f"{row['Confidence']:.1f}% conf")
        st.progress(min(max(float(row["Confidence"]) / 100.0, 0.0), 1.0))
        if drivers:
            pills = "".join(f'<span class="driver-pill">{tok} ({wt:+.2f})</span>' for tok, wt in drivers)
            st.markdown(f"**Words that pushed this result:** {pills}", unsafe_allow_html=True)
        st.markdown("**Suggested Draft Reply** *(ready-to-edit reply for staff)*")
        st.code(str(row["Action"]), language=None)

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
        <div class="kpi-card"><div class="kpi-label">Messages Triaged</div><div class="kpi-val">{len(filtered):,}</div><div class="kpi-sub">Sorted messages shown</div></div>
        <div class="kpi-card warn"><div class="kpi-label">High Urgency</div><div class="kpi-val">{high_pct}</div><div class="kpi-sub">Reply first (fastest SLA)</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Human Review</div><div class="kpi-val">{rev_pct}</div><div class="kpi-sub">Unsure &lt; {conf_cutoff:.0%} checked by staff</div></div>
        <div class="kpi-card ok"><div class="kpi-label">Avg Confidence</div><div class="kpi-val">{avg_conf}</div><div class="kpi-sub">How sure the model is</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No rows match these filters.")
    st.stop()

tab_live, tab_ops, tab_bench, tab_tickets, tab_ai = st.tabs(
    [
        "📈 Live Upload Charts",
        "⚡ Team & Reply Time (Ops & SLA)",
        "📊 Benchmark Dashboard (8 Charts)",
        "🎫 Scored Tickets",
        "🤖 AI Summaries & QA",
    ]
)

with tab_live:
    render_live_charts(filtered)

with tab_ops:
    st.markdown('<div class="mini-note">Shows auto-sorted tickets, staff hours saved, and urgent cases to check first.</div>', unsafe_allow_html=True)
    auto_count = int((filtered["Queue"] == "Auto-Route").sum())
    auto_rate = (auto_count / len(filtered)) * 100.0
    hours_saved = (auto_count * mins_per_ticket) / 60.0
    o1, o2, o3 = st.columns(3)
    o1.metric("Auto-Routed Tickets", f"{auto_count:,}", delta=f"{auto_rate:.1f}% of view")
    o2.metric("Est. Manual Hours Saved", f"{hours_saved:.1f} hrs", delta=f"at {mins_per_ticket:.1f}m/ticket")
    o3.metric("High-Urgency Backlog", f"{int((filtered['Urgency'] == 'High').sum()):,}")
    st.markdown("**Priority Escalation Preview (High Urgency, Lowest Confidence First)**")
    escalations = filtered[filtered["Urgency"] == "High"].sort_values("Confidence").head(10)
    st.dataframe(
        escalations[["Source", "Issue", "SLA", "Confidence", "Queue", "Message"]],
        width="stretch",
        hide_index=True,
    )

with tab_bench:
    render_static_dashboard()
    with st.expander("Known Dataset & Model Limitations (Viva Notes)"):
        st.markdown(
            "- **Class imbalance:** Most tweets in the benchmark are negative (~62.7% baseline), so we also track Macro F1.\n"
            "- **Domain shift:** Accuracy scores come from airline tweets; other CSVs still run live sorting, but accuracy isn't guaranteed.\n"
            "- **Guardrails:** Sarcasm and low-confidence rows go to `Human Review` before replying."
        )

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
    st.markdown('<div class="mini-note">Short problem summary per issue. REVIEW means check manually (fallback mode).</div>', unsafe_allow_html=True)
    checklist = generate_issue_summaries(filtered, top_n=5, artifacts_dir=Path(ARTIFACTS_DIR))
    st.dataframe(checklist, width="stretch", hide_index=True)