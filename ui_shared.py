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
    "ðŸš¨ Urgent Lost Bag": "Flight cancelled overnight and my checked bags have been missing for 48 hours.",
    "ðŸ˜ Tricky Sarcasm": "Oh great, another 4-hour tarmac delay with zero updates. Truly unforgettable service.",
    "ðŸ’š Happy Rider": "Smooth check-in, polite crew, and landed 15 minutes early today. Thank you!",
}

CHARTS = [
    ("1_sentiment_distribution.png", "Sentiment Distribution"),
    ("2_top_negative_issues.png", "Top Negative Issues"),
    ("3_urgency_breakdown.png", "Urgency Breakdown"),
    ("4_complaints_by_airline.png", "Complaints by Airline"),
    ("5_airline_issue_heatmap.png", "Airline Ã— Issue Heatmap"),
    ("6_sentiment_confusion_matrix.png", "Confusion Matrix"),
    ("7_top_tfidf_drivers.png", "Top TF-IDF Drivers"),
    ("8_queue_urgency_stacked.png", "Queue Ã— Urgency"),
]


def apply_aurora_theme() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', sans-serif;
            }
            .stApp {
                background:
                    radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.25), transparent 36%),
                    radial-gradient(circle at 88% 12%, rgba(236, 72, 153, 0.18), transparent 34%),
                    radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.14), transparent 38%),
                    linear-gradient(160deg, #070b14 0%, #0f172a 55%, #111827 100%);
                color: #f8fafc;
            }
            [data-testid="stSidebar"] {
                background: rgba(15, 23, 42, 0.9) !important;
                border-right: 1px solid rgba(255, 255, 255, 0.08);
            }
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 3rem;
                max-width: 1220px;
            }

            /* Hero Banner */
            .aurora-hero {
                background: linear-gradient(125deg, rgba(30, 41, 59, 0.72), rgba(49, 46, 129, 0.45));
                backdrop-filter: blur(14px);
                border: 1px solid rgba(165, 180, 252, 0.22);
                border-radius: 22px;
                padding: 1.75rem 2.1rem;
                margin-bottom: 1.35rem;
                box-shadow: 0 20px 50px -20px rgba(0, 0, 0, 0.65);
            }
            .aurora-kicker {
                display: inline-block;
                font-family: 'Space Grotesk', sans-serif;
                font-size: 0.72rem;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                color: #a5b4fc;
                background: rgba(99, 102, 241, 0.2);
                border: 1px solid rgba(165, 180, 252, 0.35);
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                margin-bottom: 0.7rem;
            }
            .aurora-title {
                font-family: 'Space Grotesk', sans-serif;
                font-size: clamp(1.85rem, 3.2vw, 2.6rem);
                font-weight: 800;
                letter-spacing: -0.03em;
                margin: 0;
                background: linear-gradient(90deg, #ffffff 0%, #c7d2fe 48%, #f9a8d4 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .aurora-sub {
                color: #cbd5e1;
                font-size: 0.96rem;
                margin: 0.45rem 0 0;
            }

            /* Glass KPI Cards */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 0.95rem;
                margin-bottom: 1.35rem;
            }
            .kpi-glass {
                background: rgba(30, 41, 59, 0.58);
                backdrop-filter: blur(12px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-top: 3px solid #818cf8;
                border-radius: 16px;
                padding: 1rem 1.2rem;
                box-shadow: 0 10px 30px -15px rgba(0, 0, 0, 0.55);
            }
            .kpi-glass.rose { border-top-color: #fb7185; }
            .kpi-glass.amber { border-top-color: #fbbf24; }
            .kpi-glass.mint { border-top-color: #34d399; }
            .kpi-label {
                font-size: 0.72rem;
                text-transform: uppercase;
                letter-spacing: 0.09em;
                color: #94a3b8;
                font-weight: 600;
            }
            .kpi-val {
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.85rem;
                font-weight: 700;
                color: #f8fafc;
                margin-top: 0.2rem;
            }
            .kpi-sub { font-size: 0.78rem; color: #94a3b8; }

            /* Verdict Banner */
            .verdict-card {
                background: rgba(15, 23, 42, 0.78);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-left: 5px solid #818cf8;
                border-radius: 16px;
                padding: 1.25rem 1.45rem;
                margin-top: 1.1rem;
                box-shadow: 0 14px 35px -18px rgba(0, 0, 0, 0.7);
            }
            .verdict-card.negative { border-left-color: #fb7185; }
            .verdict-card.positive { border-left-color: #34d399; }
            .verdict-card.neutral { border-left-color: #fbbf24; }

            .driver-chip {
                display: inline-block;
                background: rgba(99, 102, 241, 0.18);
                border: 1px solid rgba(165, 180, 252, 0.35);
                color: #e0e7ff;
                border-radius: 999px;
                padding: 0.2rem 0.65rem;
                font-size: 0.78rem;
                font-weight: 600;
                margin: 0.2rem 0.3rem 0.2rem 0;
            }
            .status-pill {
                display: inline-block;
                padding: 0.22rem 0.7rem;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
            }
            .pill-neg { background: rgba(244, 63, 94, 0.22); color: #fda4af; border: 1px solid rgba(251, 113, 133, 0.4); }
            .pill-pos { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.4); }
            .pill-neu { background: rgba(245, 158, 11, 0.22); color: #fde68a; border: 1px solid rgba(251, 191, 36, 0.4); }

            /* Dark-mode contrast fixes for inputs, labels & uploader */
            textarea,
            input[type="text"],
            div[data-baseweb="input"] > div,
            div[data-baseweb="textarea"] > div {
                background-color: #1e293b !important;
                color: #f8fafc !important;
                border-color: rgba(148, 163, 184, 0.35) !important;
                border-radius: 11px !important;
            }
            textarea::placeholder,
            input::placeholder {
                color: #94a3b8 !important;
            }
            label,
            .stMarkdown p,
            .stCaption {
                color: #e2e8f0 !important;
            }
            div[data-testid="stFileUploader"] section {
                background: rgba(30, 41, 59, 0.85) !important;
                border: 1.5px dashed rgba(165, 180, 252, 0.5) !important;
                border-radius: 14px !important;
                padding: 1rem !important;
            }
            div[data-testid="stFileUploader"] * {
                color: #e2e8f0 !important;
            }
            div[data-testid="stMetricValue"] {
                color: #f8fafc !important;
            }
            div[data-testid="stMetricDelta"] {
                color: #a5b4fc !important;
            }

            /* Inputs & Buttons */
            div.stButton > button {
                border-radius: 11px;
                font-weight: 600;
                border: 1px solid rgba(165, 180, 252, 0.3);
                background: rgba(30, 41, 59, 0.85);
                color: #f8fafc;
                transition: all 0.15s ease;
            }
            div.stButton > button:hover {
                border-color: #818cf8;
                background: rgba(79, 70, 229, 0.45);
                transform: translateY(-1px);
            }
            h2, h3 {
                font-family: 'Space Grotesk', sans-serif !important;
                color: #f8fafc !important;
            }
        
        [data-testid="stSidebarNav"] ul li:first-child a span, [data-testid="stSidebarNav"] ul li:first-child span { text-transform: capitalize !important; font-weight: 700 !important; }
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
        t_col = next(
            (lookup[k] for k in ["text", "message", "feedback", "review", "comment", "body"] if k in lookup),
            df.columns[0],
        )
        s_col = next((lookup[k] for k in ["airline", "brand", "source", "channel"] if k in lookup), None)
        src = df[s_col].fillna("CSV").astype(str) if s_col else pd.Series(["CSV"] * len(df))
        out = pd.DataFrame({"Source": src, "Message": df[t_col].astype(str).str.strip()})
        return out[out["Message"] != ""].reset_index(drop=True)
    if low.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        lines = [
            re.sub(r"\s+", " ", ln).strip()
            for p in reader.pages
            for ln in (p.extract_text() or "").splitlines()
        ]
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
        reason_pipe.predict([t])[0]
        if (s == "negative" and reason_pipe is not None)
        else ("None" if s != "negative" else "Customer Service Issue")
        for s, t in zip(preds, cleaned)
    ]
    urg = [assign_urgency(s, r, m) for s, r, m in zip(preds, issues, df["Message"])]
    queue = [
        "Human Review"
        if (c < cutoff or (s == "negative" and r == "Can't Tell") or (s != "negative" and u in {"High", "Medium"}))
        else "Auto-Route"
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
# --- AURORA POLISH (hide Deploy and the 3 dots, better contrast) ---
_aurora_base_theme = apply_aurora_theme


def apply_aurora_theme() -> None:
    _aurora_base_theme()
    st.markdown(
        """
        <style>
        [data-testid="stToolbar"], [data-testid="stMainMenu"], [data-testid="stDeployButton"],
        .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] { display:none !important; }
        #MainMenu, footer { visibility:hidden; }
        [data-testid="stHeader"] { background:transparent; }
        button[data-baseweb="tab"] { color:#f1f5f9 !important; opacity:.9; }
        [data-testid="stCodeBlock"], [data-testid="stCodeBlock"] pre, pre, code {
            background:#0f172a !important; color:#e2e8f0 !important;
            white-space:pre-wrap !important; word-break:break-word !important; }
        
        </style>
        """,
        unsafe_allow_html=True,
    )

