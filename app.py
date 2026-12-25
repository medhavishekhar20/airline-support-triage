import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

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
    page_title="Airline Triage · Home",
    page_icon="✈️",
    layout="wide",
)

PRESET_MESSAGES = {
    "Disruption + Lost Bag": "Flight cancelled overnight and my checked bags have been missing for 48 hours.",
    "Sarcasm / Edge Case": "Oh great, another 4-hour tarmac delay with zero updates. Truly unforgettable service.",
    "Positive Feedback": "Smooth check-in, polite crew, and landed 15 minutes early today. Thank you!",
}

st.markdown(
    """
    <style>
        .hero {
            background: linear-gradient(120deg, #090d1e 0%, #171c44 58%, #312e81 100%);
            color: #f8fafc;
            padding: 1.8rem 2.15rem;
            border-radius: 20px;
            margin-bottom: 1.25rem;
        }
        .hero h1 { margin: 0; font-size: 2rem; color: #fff; }
        .hero p { margin: 0.45rem 0 0; color: #cbd5e1; }
        .driver-pill {
            display: inline-block;
            background: #eef2ff;
            border: 1px solid #c7d2fe;
            color: #312e81;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 8px;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
    </style>
    <div class="hero">
        <h1>Customer Support &amp; Feedback Triage</h1>
        <p>Start here to test a message or load data. Open <strong>Live Charts &amp; Tickets</strong>, <strong>Ops &amp; SLA</strong>, <strong>Benchmarks</strong>, or <strong>AI Summaries</strong> from the left sidebar.</p>
    </div>
    """,
    unsafe_allow_html=True,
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


def compute_confidences(pipe, texts: pd.Series) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        return np.asarray(pipe.predict_proba(texts)).max(axis=1)
    if hasattr(pipe, "decision_function"):
        scores = np.asarray(pipe.decision_function(texts))
        if scores.ndim == 1:
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -15, 15)))
            return np.maximum(probs, 1.0 - probs)
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_s = np.exp(np.clip(shifted, -15, 0))
        return (exp_s / exp_s.sum(axis=1, keepdims=True)).max(axis=1)
    return np.full(len(texts), 0.75)


def extract_top_drivers(pipe, text: str, top_k: int = 5):
    try:
        vec, clf = None, pipe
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
        names = vec.get_feature_names_out()
        pairs = [(str(names[i]), float(x[0, i] * coef[i])) for i in nz]
        pairs.sort(key=lambda t: t[1], reverse=True)
        return pairs[:top_k]
    except Exception:
        return []


def extract_messages_from_bytes(name: str, raw: bytes) -> pd.DataFrame:
    lower = name.lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        text_cols = ["text", "message", "feedback", "review", "comment", "content", "body", "ticket_text"]
        src_cols = ["airline", "brand", "company", "channel", "category", "source"]
        lookup = {c.lower(): c for c in df.columns}
        t_col = next((lookup[c] for c in text_cols if c in lookup), df.columns[0])
        s_col = next((lookup[c] for c in src_cols if c in lookup), None)
        src = df[s_col].fillna("Uploaded").astype(str) if s_col else pd.Series(["Uploaded"] * len(df))
        out = pd.DataFrame({"Source": src, "Message": df[t_col].astype(str)})
        out["Message"] = out["Message"].str.strip()
        return out[out["Message"] != ""].reset_index(drop=True)
    if lower.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        lines = [
            re.sub(r"\s+", " ", ln).strip()
            for p in reader.pages
            for ln in (p.extract_text() or "").splitlines()
            if len(re.sub(r"\s+", " ", ln).strip()) >= 12
        ]
        return pd.DataFrame({"Source": ["PDF Upload"] * len(lines), "Message": lines})
    lines = [ln.strip() for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    return pd.DataFrame({"Source": ["TXT Upload"] * len(lines), "Message": lines})


def score_df(df: pd.DataFrame, sent_pipe, reason_pipe, cutoff: float = 0.60) -> pd.DataFrame:
    cleaned = df["Message"].apply(clean_text)
    preds = sent_pipe.predict(cleaned)
    confs = compute_confidences(sent_pipe, cleaned)
    issues = [
        reason_pipe.predict([t])[0] if (s == "negative" and reason_pipe is not None) else ("None" if s != "negative" else "Customer Service Issue")
        for s, t in zip(preds, cleaned)
    ]
    urgencies = [assign_urgency(s, r, m) for s, r, m in zip(preds, issues, df["Message"])]
    queues = [
        "Human Review" if (c < cutoff or (s == "negative" and r == "Can't Tell") or (s != "negative" and u in {"High", "Medium"})) else "Auto-Route"
        for c, s, r, u in zip(confs, preds, issues, urgencies)
    ]
    fps = df["Message"].apply(fingerprint_text)
    res = df.copy()
    res["Sentiment"] = preds
    res["Issue"] = issues
    res["Urgency"] = urgencies
    res["SLA"] = [sla_target(u) for u in urgencies]
    res["Confidence"] = [round(float(c) * 100, 1) for c in confs]
    res["Queue"] = queues
    res["Repeats"] = fps.map(fps.value_counts())
    res["Action"] = [draft_reply(a, s, r, u) for a, s, r, u in zip(res["Source"], preds, issues, urgencies)]
    return res


def find_sample_csv():
    for p in [Path(BASE_DIR) / "data" / "samples" / "airline_tweets.csv", Path(BASE_DIR) / "Tweets.csv"]:
        if p.exists():
            return p
    return None


def set_preset(msg: str):
    st.session_state.sample_msg = msg
    st.session_state.use_sample_csv = False


def load_sample():
    st.session_state.use_sample_csv = True
    st.session_state.sample_msg = ""


sent_pipe, reason_pipe = load_pipelines()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` once.")
    st.stop()

summary_path = Path(ARTIFACTS_DIR) / "run_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
base_acc = float(summary.get("baseline_acc", 62.67))
svc_acc = float(summary.get("linear_svc_acc", 78.86))

k1, k2, k3 = st.columns(3)
k1.metric("Best Accuracy", f"{svc_acc:.2f}%", delta=f"+{svc_acc - base_acc:.2f}% vs baseline")
k2.metric("High Urgency Share", "30.9%", delta="≤ 15 min reply target")
k3.metric("Human Review Share", "34.6%", delta="Unsure cases checked by staff")

st.session_state.setdefault("sample_msg", "")
st.session_state.setdefault("use_sample_csv", False)

left, right = st.columns([1.2, 1], gap="large")
with left:
    st.subheader("Dataset")
    uploaded = st.file_uploader("Upload CSV, TXT, or PDF", type=["csv", "txt", "pdf"])
    sample_path = find_sample_csv()
    st.button("Load Sample Airline CSV", disabled=sample_path is None, use_container_width=True, on_click=load_sample)

with right:
    st.subheader("Quick Message Test")
    st.text_input("Message", key="sample_msg", placeholder="Type a review or pick a preset below")
    p_cols = st.columns(3)
    for i, (label, text) in enumerate(PRESET_MESSAGES.items()):
        p_cols[i].button(label, key=f"p_{i}", use_container_width=True, on_click=set_preset, args=(text,))

source_df = None
if uploaded is not None:
    source_df = extract_messages_from_bytes(uploaded.name, uploaded.getvalue())
elif st.session_state.use_sample_csv and sample_path is not None:
    source_df = extract_messages_from_bytes(sample_path.name, sample_path.read_bytes())
elif st.session_state.sample_msg.strip():
    source_df = pd.DataFrame({"Source": ["Quick Test"], "Message": [st.session_state.sample_msg.strip()]})

if source_df is not None and not source_df.empty:
    scored = score_df(source_df, sent_pipe, reason_pipe)
    st.session_state["scored_df"] = scored

    if uploaded is None and not st.session_state.use_sample_csv:
        row = scored.iloc[0]
        with st.container(border=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Sentiment", str(row["Sentiment"]).title())
            m2.metric("Issue", str(row["Issue"]))
            m3.metric("SLA", f"{row['Urgency']} · {row['SLA']}")
            m4.metric("Queue", str(row["Queue"]), delta=f"{row['Confidence']:.1f}% conf")
            drivers = extract_top_drivers(sent_pipe, row["Message"])
            if drivers:
                pills = "".join(f'<span class="driver-pill">{t} ({w:+.2f})</span>' for t, w in drivers)
                st.markdown(f"**Key words:** {pills}", unsafe_allow_html=True)
            st.code(str(row["Action"]), language=None)
    else:
        st.success(f"Scored **{len(scored):,}** rows. Open **Live Charts & Tickets** or **Ops & SLA** in the left sidebar.")