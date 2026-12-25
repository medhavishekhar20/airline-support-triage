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

PRESETS = {
    "Urgent Lost Bag": "Flight cancelled overnight and my checked bags have been missing for 48 hours.",
    "Tricky Sarcasm": "Oh great, another 4-hour tarmac delay with zero updates. Truly unforgettable service.",
    "Happy Rider": "Smooth check-in, polite crew, and landed 15 minutes early today. Thank you!",
}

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


def apply_editorial_theme() -> None:
    st.markdown(
        """
        <style>
            .stApp { background: #fafaf9; color: #1c1917; }
            .desk-header {
                display: flex; justify-content: space-between; align-items: flex-end;
                border-bottom: 2px solid #1c1917; padding-bottom: 0.9rem; margin-bottom: 1.4rem;
            }
            .desk-kicker {
                font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
                color: #b45309; font-weight: 700;
            }
            .desk-title { font-size: 2rem; font-weight: 800; margin: 0.15rem 0 0; letter-spacing: -0.03em; }
            .verdict-box {
                background: #ffffff; border: 1px solid #d6d3d1; border-left: 5px solid #b45309;
                border-radius: 10px; padding: 1.25rem 1.4rem; margin-top: 1rem;
            }
            .chip {
                display: inline-block; background: #f5f5f4; border: 1px solid #d6d3d1;
                border-radius: 6px; padding: 0.18rem 0.5rem; font-size: 0.78rem; margin: 0.15rem 0.25rem 0 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_models():
    s_path = Path(ARTIFACTS_DIR) / "sentiment_pipeline.joblib"
    r_path = Path(ARTIFACTS_DIR) / "reason_pipeline.joblib"
    if not s_path.exists():
        return None, None
    return joblib.load(s_path), (joblib.load(r_path) if r_path.exists() else None)


def get_metrics() -> dict:
    p = Path(ARTIFACTS_DIR) / "run_summary.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    base = float(data.get("baseline_acc", 62.67))
    svc = float(data.get("linear_svc_acc", 78.86))
    return {"base": base, "svc": svc, "lift": svc - base}


def find_sample_csv() -> Path | None:
    for p in [Path(BASE_DIR) / "data" / "samples" / "airline_tweets.csv", Path(BASE_DIR) / "Tweets.csv"]:
        if p.exists():
            return p
    return None


def parse_upload(name: str, raw: bytes) -> pd.DataFrame:
    low = name.lower()
    if low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        lookup = {c.lower(): c for c in df.columns}
        t_col = next((lookup[k] for k in ["text", "message", "feedback", "review", "comment", "body"] if k in lookup), df.columns[0])
        s_col = next((lookup[k] for k in ["airline", "brand", "source", "channel"] if k in lookup), None)
        src = df[s_col].fillna("CSV").astype(str) if s_col else pd.Series(["CSV"] * len(df))
        out = pd.DataFrame({"Source": src, "Message": df[t_col].astype(str).str.strip()})
        return out[out["Message"] != ""].reset_index(drop=True)
    if low.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        lines = [re.sub(r"\s+", " ", ln).strip() for p in reader.pages for ln in (p.extract_text() or "").splitlines()]
        lines = [ln for ln in lines if len(ln) >= 12]
        return pd.DataFrame({"Source": ["PDF"] * len(lines), "Message": lines})
    lines = [ln.strip() for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    return pd.DataFrame({"Source": ["TXT"] * len(lines), "Message": lines})


def _confidences(pipe, texts: pd.Series) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        return np.asarray(pipe.predict_proba(texts)).max(axis=1)
    if hasattr(pipe, "decision_function"):
        scores = np.asarray(pipe.decision_function(texts))
        if scores.ndim == 1:
            p = 1.0 / (1.0 + np.exp(-np.clip(scores, -15, 15)))
            return np.maximum(p, 1.0 - p)
        s = scores - scores.max(axis=1, keepdims=True)
        e = np.exp(np.clip(s, -15, 0))
        return (e / e.sum(axis=1, keepdims=True)).max(axis=1)
    return np.full(len(texts), 0.75)


def score_batch(df: pd.DataFrame, sent_pipe, reason_pipe, cutoff: float = 0.60) -> pd.DataFrame:
    cleaned = df["Message"].apply(clean_text)
    preds = sent_pipe.predict(cleaned)
    confs = _confidences(sent_pipe, cleaned)
    issues = [
        reason_pipe.predict([t])[0] if (s == "negative" and reason_pipe is not None) else ("None" if s != "negative" else "Customer Service Issue")
        for s, t in zip(preds, cleaned)
    ]
    urg = [assign_urgency(s, r, m) for s, r, m in zip(preds, issues, df["Message"])]
    queue = [
        "Human Review" if (c < cutoff or (s == "negative" and r == "Can't Tell") or (s != "negative" and u in {"High", "Medium"})) else "Auto-Route"
        for c, s, r, u in zip(confs, preds, issues, urg)
    ]
    fps = df["Message"].apply(fingerprint_text)
    out = df.copy()
    out["Sentiment"] = preds
    out["Issue"] = issues
    out["Urgency"] = urg
    out["SLA"] = [sla_target(u) for u in urg]
    out["Confidence"] = np.round(confs * 100, 1)
    out["Queue"] = queue
    out["Repeats"] = fps.map(fps.value_counts())
    out["Reply"] = [draft_reply(a, s, r, u) for a, s, r, u in zip(out["Source"], preds, issues, urg)]
    return out


def top_words(pipe, text: str, n: int = 5) -> list[tuple[str, float]]:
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
        c = clean_text(text)
        x = vec.transform([c])
        label = pipe.predict([c])[0]
        classes = list(clf.classes_)
        if label not in classes:
            return []
        idx = classes.index(label)
        coef = clf.coef_[idx] if clf.coef_.ndim > 1 else clf.coef_[0]
        names = vec.get_feature_names_out()
        scored = [(str(names[i]), float(x[0, i] * coef[i])) for i in x.nonzero()[1]]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:n]
    except Exception:
        return []