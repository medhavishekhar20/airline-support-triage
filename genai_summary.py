import json
import os
import re
from pathlib import Path
from typing import Any
from urllib import request

import pandas as pd


def _tokenize_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in {"the", "and", "for", "with", "from", "that", "this"}}


def evaluate_summary_quality(issue: str, summary: str, source_messages: list[str]) -> dict[str, Any]:
    source_blob = " ".join(source_messages[:25])
    source_terms = _tokenize_terms(source_blob)
    summary_terms = _tokenize_terms(summary)

    overlap = len(source_terms & summary_terms) / max(1, len(summary_terms))
    grounded = overlap >= 0.15
    relevant = issue.lower() in summary.lower() or overlap >= 0.20
    clear = 8 <= len(summary.split()) <= 45 and summary.strip().endswith((".", "!", "?"))

    score = int(relevant) + int(grounded) + int(clear)
    return {
        "relevance": "PASS" if relevant else "REVIEW",
        "grounding": "PASS" if grounded else "REVIEW",
        "clarity": "PASS" if clear else "REVIEW",
        "grounding_overlap": round(overlap, 2),
        "checklist_score": f"{score}/3",
    }


def _call_gemini(prompt: str, api_key: str) -> str | None:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 120},
    }
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        text = " ".join(p.get("text", "") for p in parts).strip()
        return text or None
    except Exception:
        return None


def generate_issue_summaries(
    df: pd.DataFrame,
    top_n: int = 5,
    artifacts_dir: Path | None = None,
) -> pd.DataFrame:
    neg_df = df[df["Sentiment"] == "negative"] if "Sentiment" in df.columns else df
    issue_counts = neg_df["Issue"].value_counts().head(top_n) if "Issue" in neg_df.columns else pd.Series(dtype=int)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    rows: list[dict[str, Any]] = []

    for issue, count in issue_counts.items():
        sample_msgs = (
            neg_df[neg_df["Issue"] == issue]["Message"].dropna().astype(str).head(15).tolist()
        )
        fallback = (
            f"Recurring {issue} complaints ({int(count)} cases): prioritize affected flights, "
            f"confirm rebooking or baggage tracking, and verify SLA escalation."
        )
        summary = fallback
        mode = "deterministic_fallback"

        if api_key:
            prompt = (
                f"Summarize these {issue} customer complaints in one concise support-ops sentence "
                f"grounded strictly in the messages:\n" + "\n".join(f"- {m}" for m in sample_msgs[:8])
            )
            llm_out = _call_gemini(prompt, api_key)
            if llm_out:
                summary = llm_out
                mode = "gemini_api"

        qa = evaluate_summary_quality(str(issue), summary, sample_msgs)
        rows.append(
            {
                "Issue": str(issue),
                "Negative_Count": int(count),
                "Mode": mode,
                "Resolution_Summary": summary,
                "Relevance": qa["relevance"],
                "Factual_Grounding": qa["grounding"],
                "Clarity": qa["clarity"],
                "Grounding_Overlap": qa["grounding_overlap"],
                "Checklist_Score": qa["checklist_score"],
            }
        )

    checklist_df = pd.DataFrame(rows)
    if artifacts_dir is not None and not checklist_df.empty:
        artifacts_dir.mkdir(exist_ok=True)
        checklist_df.to_csv(artifacts_dir / "summary_checklist.csv", index=False, encoding="utf-8")
    return checklist_df