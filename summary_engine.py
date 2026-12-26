"""Shared logic: scores tweets with the saved models and builds issue summaries + quality checks."""
import os
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

try:
    from triage_app import clean_text
except Exception:
    def clean_text(t):
        t = str(t).lower()
        t = re.sub(r"@\w+|https?://\S+|#", " ", t)
        t = re.sub(r"[^a-z0-9\s']", " ", t)
        return re.sub(r"\s+", " ", t).strip()

PLAYBOOK = {
    "Customer Service Issue": ("Apologise, assign a named agent and call back within the SLA.",
                               ["Route to a senior agent", "Log the case number", "Follow up after 24 hours"]),
    "Late Flight": ("Share the live delay status and offer rebooking or meal vouchers.",
                    ["Send proactive delay alerts", "Offer rebooking options", "Issue meal vouchers after 2 hours"]),
    "Cancelled Flight": ("Offer the next available flight or a full refund, and confirm in writing.",
                         ["Rebook on the next flight", "Offer a refund option", "Send written confirmation"]),
    "Lost Luggage": ("Open a baggage trace, share the reference number and give delivery updates.",
                     ["Open a baggage trace", "Share the reference number", "Deliver the bag to the passenger's address"]),
    "Flight Attendant Complaints": ("Escalate to cabin-crew quality and acknowledge the passenger.",
                                    ["Send to cabin-crew quality team", "Acknowledge within 24 hours", "Share the outcome"]),
    "Flight Booking Problems": ("Fix the booking, waive change fees and send a new confirmation.",
                                ["Correct the booking", "Waive change fees", "Send a new confirmation"]),
    "Bad Flight": ("Acknowledge the experience and offer a goodwill gesture.",
                   ["Acknowledge the experience", "Offer a goodwill credit", "Collect more detail"]),
    "Damaged Luggage": ("Log a damage claim and arrange repair or compensation.",
                        ["Log a damage claim", "Request photos", "Repair or compensate"]),
    "Food and Beverages": ("Pass feedback to catering and offer a small goodwill credit.",
                           ["Forward to catering", "Offer a goodwill credit", "Track repeat complaints"]),
    "longlines": ("Review staffing at the affected desk and update the passenger on wait time.",
                  ["Review desk staffing", "Open extra counters at peak times", "Post wait-time updates"]),
}
STOP = set(
    "the and for you your that this with have has was were not but are from they them what when why how will would "
    "could should just about been there their than then into over after before again very much more most only also "
    "get got can cant dont didnt wont its it's flight flights airline airlines united american southwest delta virgin "
    "america airways usairways jetblue amp".split()
)


def _find(*names):
    for folder in (ROOT, ROOT / "data", ROOT / "artifacts"):
        for n in names:
            p = folder / n
            if p.exists():
                return p
    return None


@st.cache_data(show_spinner="Analysing complaints...")
def load_scored(uploaded_bytes=None):
    """Return a DataFrame with columns: text, airline, Sentiment, Issue."""
    import io

    raw = None
    if uploaded_bytes is not None:
        raw = pd.read_csv(io.BytesIO(uploaded_bytes))
    else:
        p = _find("Tweets.csv")
        if p is not None:
            raw = pd.read_csv(p)
    if raw is not None and "text" in raw.columns:
        s_path, r_path = _find("sentiment_pipeline.joblib"), _find("reason_pipeline.joblib")
        if s_path is not None and r_path is not None:
            sent, reason = joblib.load(s_path), joblib.load(r_path)
            df = raw.dropna(subset=["text"]).drop_duplicates(subset="text").copy()
            cleaned = df["text"].map(clean_text)
            df["Sentiment"] = sent.predict(cleaned)
            df["Issue"] = "None"
            neg = df["Sentiment"] == "negative"
            if neg.any():
                df.loc[neg, "Issue"] = reason.predict(cleaned[neg])
            if "airline" not in df.columns:
                df["airline"] = ""
            return df[["text", "airline", "Sentiment", "Issue"]].reset_index(drop=True)
    # fallback: a saved predictions file
    p = _find("triage_predictions.csv")
    if p is not None:
        d = pd.read_csv(p)
        low = {c.lower(): c for c in d.columns}
        tcol = next((low[k] for k in ("text", "message") if k in low), None)
        if tcol and "sentiment" in low and "issue" in low:
            out = pd.DataFrame({
                "text": d[tcol].astype(str),
                "airline": d[low["airline"]].astype(str) if "airline" in low else (d[low["source"]].astype(str) if "source" in low else ""),
                "Sentiment": d[low["sentiment"]].astype(str),
                "Issue": d[low["issue"]].astype(str),
            })
            return out
    return None


def llm_summary(issue, n, share, examples):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic

        msg = anthropic.Anthropic(api_key=key).messages.create(
            model=os.getenv("LLM_MODEL", "claude-sonnet-4-5"),
            max_tokens=220,
            messages=[{"role": "user", "content": (
                f"Using ONLY the tweets below, write a 2-sentence resolution summary for '{issue}' "
                f"({n} complaints, {share:.0f}% of complaints). Do not invent facts, numbers or policies.\n\n"
                + "\n".join(f"- {e}" for e in examples))}],
        )
        return msg.content[0].text.strip()
    except Exception:
        return None


def build_summaries(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    neg = df[(df["Sentiment"] == "negative") & (~df["Issue"].isin(["None", "Can't Tell"]))]
    total = len(neg)
    rows = []
    for rank, (issue, n) in enumerate(neg["Issue"].value_counts().head(top_n).items(), start=1):
        sub = neg[neg["Issue"] == issue]
        share = n / total * 100
        airlines = sub["airline"].replace("", np.nan).dropna().value_counts()
        words = Counter(
            w for t in sub["text"].map(clean_text) for w in re.findall(r"[a-z]{4,}", t) if w not in STOP
        )
        keywords = [w for w, _ in words.most_common(5)]
        scored = sub.assign(_h=sub["text"].map(lambda t: sum(k in clean_text(t) for k in keywords)),
                            _l=sub["text"].str.len())
        pick = scored[(scored["_l"] > 45) & (scored["_l"] < 180)].sort_values("_h", ascending=False).head(3)
        examples = pick["text"].str.replace(r"@\w+\s?", "", regex=True).str.strip().tolist()
        action, steps = PLAYBOOK.get(issue, ("Review each case manually.", ["Review", "Respond", "Follow up"]))

        parts = [f"{issue} is the number {rank} complaint, with {n:,} cases ({share:.0f}% of all complaints)."]
        allowed = {f"{n:,}", str(n), f"{share:.0f}", str(rank)}
        if len(airlines) >= 2:
            parts.append(f"It is reported most for {airlines.index[0]} ({airlines.iloc[0]:,}) and {airlines.index[1]} ({airlines.iloc[1]:,}).")
            allowed |= {f"{airlines.iloc[0]:,}", str(airlines.iloc[0]), f"{airlines.iloc[1]:,}", str(airlines.iloc[1])}
        elif len(airlines) == 1:
            parts.append(f"It is reported mostly for {airlines.index[0]} ({airlines.iloc[0]:,}).")
            allowed |= {f"{airlines.iloc[0]:,}", str(airlines.iloc[0])}
        if keywords:
            parts.append("Common words: " + ", ".join(keywords[:4]) + ".")
        parts.append("Recommended response: " + action)
        text = " ".join(parts)
        mode = "Data-grounded template"
        ai = llm_summary(issue, n, share, examples)
        if ai:
            text, mode = ai, "LLM"

        nums = set(re.findall(r"\d[\d,]*", text))
        words_n = len(text.split())
        key_word = issue.lower().split()[0]
        rows.append({
            "Issue": issue, "Complaints": int(n), "Share %": round(share, 1), "Mode": mode,
            "Summary": text, "Keywords": keywords, "Examples": examples, "Steps": steps,
            "Relevance": "PASS" if key_word in text.lower() else "REVIEW",
            "Factual grounding": "PASS" if (mode != "LLM" and nums <= allowed) or (mode == "LLM" and nums <= allowed) else "REVIEW",
            "Clarity": "PASS" if 15 <= words_n <= 90 and text.rstrip().endswith((".", "!")) else "REVIEW",
            "Evidence": "PASS" if len(examples) >= 3 and n >= 30 else "REVIEW",
        })
    return pd.DataFrame(rows)