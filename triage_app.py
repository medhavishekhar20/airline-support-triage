import argparse
import html
import json
import os
import re
import webbrowser
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Tweets.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def clean_text(text: str) -> str:
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fingerprint_text(text: str) -> str:
    t = clean_text(text)
    t = re.sub(r"\b\d+\b", "<num>", t)
    tokens = [tok for tok in t.split() if len(tok) > 2][:8]
    return " ".join(tokens) if tokens else "empty"


def assign_urgency(sentiment: str, reason: str, text: str) -> str:
    t = html.unescape(str(text)).lower()
    high_kw = [
        "cancelled", "canceled", "stranded", "lost bag", "baggage",
        "refund", "hours", "worst", "lawsuit", "medical", "lost", "headphones",
    ]
    medium_kw = [
        "check in", "could not", "status", "phone number", "reservation",
        "delayed", "late", "no one answering", "missing",
    ]
    if sentiment == "negative" and (
        reason in {"Cancelled Flight", "Lost Luggage", "Damaged Luggage", "Customer Service Issue"}
        or any(k in t for k in high_kw)
    ):
        return "High"
    if any(k in t for k in high_kw):
        return "High"
    if sentiment == "negative" or any(k in t for k in medium_kw):
        return "Medium"
    return "Low"


def sla_target(urgency: str) -> str:
    return {"High": "<= 15 min", "Medium": "<= 2 hrs", "Low": "<= 24 hrs"}.get(urgency, "<= 24 hrs")


def draft_reply(airline: str, sentiment: str, issue: str, urgency: str) -> str:
    # Optional offline-safe hook: keep deterministic fallback unless user wires an SDK call.
    _ = os.getenv("GEMINI_API_KEY")
    if urgency == "High":
        return f"Priority escalation for {airline}: apologize, open {issue} case, offer rebooking/voucher."
    if sentiment == "negative":
        return f"Acknowledge {issue} feedback for {airline}, request booking ref, log for follow-up."
    return f"Thank customer for engaging with {airline}; no escalation required."


def add_bar_labels(ax, fmt="{:,.0f}", horizontal=False) -> None:
    for p in ax.patches:
        if horizontal:
            val = p.get_width()
            if val > 0:
                ax.text(
                    val + ax.get_xlim()[1] * 0.012,
                    p.get_y() + p.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    ha="left",
                    fontsize=9,
                    fontweight="bold",
                )
        else:
            val = p.get_height()
            if val > 0:
                ax.text(
                    p.get_x() + p.get_width() / 2,
                    val + ax.get_ylim()[1] * 0.015,
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )


def score_single_message(message: str) -> None:
    sent_pipe_path = ARTIFACTS_DIR / "sentiment_pipeline.joblib"
    reason_pipe_path = ARTIFACTS_DIR / "reason_pipeline.joblib"
    if not sent_pipe_path.exists():
        raise FileNotFoundError("Run the full pipeline first to generate saved model artifacts.")

    sent_pipe = joblib.load(sent_pipe_path)
    cleaned = clean_text(message)
    pred_sent = sent_pipe.predict([cleaned])[0]
    conf = float(sent_pipe.predict_proba([cleaned]).max()) * 100

    pred_issue = "None"
    if pred_sent == "negative" and reason_pipe_path.exists():
        reason_pipe = joblib.load(reason_pipe_path)
        pred_issue = reason_pipe.predict([cleaned])[0]

    urg = assign_urgency(pred_sent, pred_issue, message)
    queue = (
        "Human Review"
        if (conf < 60.0 or (pred_sent == "negative" and pred_issue == "Can't Tell") or (pred_sent != "negative" and urg in {"High", "Medium"}))
        else "Auto-Route"
    )
    print(
        json.dumps(
            {
                "message": html.unescape(message),
                "sentiment": pred_sent,
                "issue": pred_issue,
                "urgency": urg,
                "sla": sla_target(urg),
                "confidence_pct": round(conf, 1),
                "queue": queue,
                "draft_reply": draft_reply("Airline", pred_sent, pred_issue, urg),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Airline Customer Support Triage Pipeline")
    parser.add_argument("--no-open", action="store_true", help="Do not open Chrome automatically")
    parser.add_argument("--text", type=str, default="", help="Score a single message using saved pipelines")
    parser.add_argument("--sample-rows", type=int, default=200, help="Rows embedded in interactive HTML report")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    if args.text:
        score_single_message(args.text)
        return

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Tweets.csv not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["text", "airline_sentiment"]).copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df["fingerprint"] = df["text"].apply(fingerprint_text)
    fp_counts = df["fingerprint"].value_counts()
    df["repeat_count"] = df["fingerprint"].map(fp_counts)

    # 1. Split & benchmark multiple models
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["airline_sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["airline_sentiment"],
    )

    dummy_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ]).fit(X_train, y_train)
    dummy_acc = accuracy_score(y_test, dummy_pipe.predict(X_test))

    sent_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced")),
    ]).fit(X_train, y_train)
    y_pred_sent = sent_pipe.predict(X_test)
    sent_acc = accuracy_score(y_test, y_pred_sent)
    sent_f1_w = f1_score(y_test, y_pred_sent, average="weighted")
    sent_f1_m = f1_score(y_test, y_pred_sent, average="macro")

    svc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LinearSVC(class_weight="balanced")),
    ]).fit(X_train, y_train)
    svc_acc = accuracy_score(y_test, svc_pipe.predict(X_test))
    svc_f1_m = f1_score(y_test, svc_pipe.predict(X_test), average="macro")

    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.5)),
    ]).fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb_pipe.predict(X_test))
    nb_f1_m = f1_score(y_test, nb_pipe.predict(X_test), average="macro")

    labels = ["negative", "neutral", "positive"]
    cm_norm = confusion_matrix(y_test, y_pred_sent, labels=labels, normalize="true")

    # 2. Negative reason pipeline
    neg_df = df[(df["airline_sentiment"] == "negative") & df["negativereason"].notna()].copy()
    if len(neg_df) > 50:
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            neg_df["clean_text"],
            neg_df["negativereason"],
            test_size=0.2,
            random_state=42,
            stratify=neg_df["negativereason"],
        )
        reason_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced")),
        ]).fit(Xr_train, yr_train)
        yr_pred = reason_pipe.predict(Xr_test)
        reason_acc = accuracy_score(yr_test, yr_pred)
        reason_f1_w = f1_score(yr_test, yr_pred, average="weighted")
        reason_f1_m = f1_score(yr_test, yr_pred, average="macro")
        reason_report = classification_report(yr_test, yr_pred, zero_division=0)
        joblib.dump(reason_pipe, ARTIFACTS_DIR / "reason_pipeline.joblib")
    else:
        reason_pipe = None
        reason_acc = reason_f1_w = reason_f1_m = 0.0
        reason_report = "Insufficient negative reason samples."

    joblib.dump(sent_pipe, ARTIFACTS_DIR / "sentiment_pipeline.joblib")

    # 3. Full dataset predictions + triage metadata
    pred_sentiment = sent_pipe.predict(df["clean_text"])
    confidence = sent_pipe.predict_proba(df["clean_text"]).max(axis=1)

    pred_issue = []
    for sent, clean_txt, actual_reason in zip(pred_sentiment, df["clean_text"], df["negativereason"].fillna("None")):
        if sent == "negative" and reason_pipe is not None:
            issue = reason_pipe.predict([clean_txt])[0]
        else:
            issue = "None" if sent != "negative" else str(actual_reason)
        pred_issue.append(issue)

    pred_urgency = [assign_urgency(s, r, t) for s, r, t in zip(pred_sentiment, pred_issue, df["text"])]
    queue = [
        "Human Review"
        if (conf < 0.60 or (sent == "negative" and issue == "Can't Tell") or (sent != "negative" and urg in {"High", "Medium"}))
        else "Auto-Route"
        for conf, sent, issue, urg in zip(confidence, pred_sentiment, pred_issue, pred_urgency)
    ]
    sla_col = [sla_target(u) for u in pred_urgency]
    airlines_col = df["airline"] if "airline" in df.columns else pd.Series(["Unknown"] * len(df))
    replies_col = [draft_reply(a, s, i, u) for a, s, i, u in zip(airlines_col, pred_sentiment, pred_issue, pred_urgency)]

    out_df = pd.DataFrame(
        {
            "Airline": airlines_col,
            "Message": [html.unescape(str(t)) for t in df["text"]],
            "Sentiment": pred_sentiment,
            "Issue": pred_issue,
            "Urgency": pred_urgency,
            "SLA": sla_col,
            "Confidence": [round(float(c) * 100, 1) for c in confidence],
            "Repeat_Count": df["repeat_count"].values,
            "Queue": queue,
            "Draft_Action": replies_col,
        }
    )
    csv_out = BASE_DIR / "triage_predictions.csv"
    out_df.to_csv(csv_out, index=False, encoding="utf-8")

    # 4. Charts (1-8)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    vc_sent = out_df["Sentiment"].value_counts().reindex(labels).fillna(0)
    vc_sent.plot(kind="bar", color=["#dc2626", "#6b7280", "#16a34a"], ax=ax)
    ax.set_title("Sentiment Distribution")
    ax.set_xlabel("Sentiment", labelpad=8)
    ax.set_ylabel("Tweet Count")
    ax.set_ylim(0, vc_sent.max() * 1.15)
    add_bar_labels(ax)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "1_sentiment_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    neg_df_out = out_df[out_df["Sentiment"] == "negative"]
    neg_issues = neg_df_out["Issue"].value_counts().head(8).sort_values()
    neg_issues.plot(kind="barh", color="#2563eb", ax=ax)
    ax.set_title("Top Negative Issues")
    ax.set_xlabel("Count")
    ax.set_xlim(0, neg_issues.max() * 1.18)
    add_bar_labels(ax, horizontal=True)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "2_top_negative_issues.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    vc_urg = out_df["Urgency"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
    vc_urg.plot(kind="bar", color=["#b91c1c", "#d97706", "#0284c7"], ax=ax)
    ax.set_title("Triage Urgency Breakdown")
    ax.set_xlabel("Urgency", labelpad=10)
    ax.set_ylabel("Tweet Count")
    ax.set_ylim(0, vc_urg.max() * 1.15)
    add_bar_labels(ax)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "3_urgency_breakdown.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    vc_air = neg_df_out["Airline"].value_counts()
    vc_air.plot(kind="bar", color="#7c3aed", ax=ax)
    ax.set_title("Complaints by Airline")
    ax.set_xlabel("Airline", labelpad=8)
    ax.set_ylabel("Negative Tweets")
    ax.set_ylim(0, vc_air.max() * 1.15)
    add_bar_labels(ax)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "4_complaints_by_airline.png", dpi=150)
    plt.close(fig)

    top_issues = neg_df_out["Issue"].value_counts().head(6).index
    pivot = pd.crosstab(
        neg_df_out[neg_df_out["Issue"].isin(top_issues)]["Airline"],
        neg_df_out[neg_df_out["Issue"].isin(top_issues)]["Issue"],
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Airline vs. Top Negative Issues")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "5_airline_issue_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Sentiment Confusion Matrix (Normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "6_sentiment_confusion_matrix.png", dpi=150)
    plt.close(fig)

    vec_sent = sent_pipe.named_steps["tfidf"]
    clf_sent = sent_pipe.named_steps["clf"]
    feature_names = np.array(vec_sent.get_feature_names_out())
    neg_idx = list(clf_sent.classes_).index("negative")
    coefs = clf_sent.coef_[neg_idx]
    top_neg_idx = np.argsort(coefs)[-10:]
    top_terms = pd.Series(coefs[top_neg_idx], index=feature_names[top_neg_idx])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    top_terms.plot(kind="barh", color="#be123c", ax=ax)
    ax.set_title("Top TF-IDF Terms Driving Negative Sentiment")
    ax.set_xlabel("Logistic Regression Weight")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "7_top_tfidf_drivers.png", dpi=150)
    plt.close(fig)

    q_tab = pd.crosstab(out_df["Urgency"], out_df["Queue"]).reindex(["High", "Medium", "Low"]).fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    q_tab.plot(kind="bar", stacked=True, color=["#16a34a", "#7c3aed"], ax=ax)
    ax.set_title("Urgency vs. Routing Queue (Ops Proof)")
    ax.set_xlabel("Urgency", labelpad=10)
    ax.set_ylabel("Tweet Count")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "8_queue_urgency_stacked.png", dpi=150)
    plt.close(fig)

    # Save audit artifacts
    top_airline = neg_df_out["Airline"].value_counts().index[0] if len(neg_df_out) else "N/A"
    top_issue = neg_df_out["Issue"].value_counts().index[0] if len(neg_df_out) else "N/A"
    review_pct = float((out_df["Queue"] == "Human Review").mean() * 100)
    high_urg_pct = float((out_df["Urgency"] == "High").mean() * 100)
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    summary_payload = {
        "generated_at": run_ts,
        "rows_analyzed": int(len(out_df)),
        "high_urgency_pct": round(high_urg_pct, 2),
        "human_review_pct": round(review_pct, 2),
        "models": {
            "dummy_acc": round(float(dummy_acc), 4),
            "logreg_acc": round(float(sent_acc), 4),
            "logreg_macro_f1": round(float(sent_f1_m), 4),
            "logreg_weighted_f1": round(float(sent_f1_w), 4),
            "linearsvc_acc": round(float(svc_acc), 4),
            "linearsvc_macro_f1": round(float(svc_f1_m), 4),
            "multinomial_nb_acc": round(float(nb_acc), 4),
            "multinomial_nb_macro_f1": round(float(nb_f1_m), 4),
            "reason_acc": round(float(reason_acc), 4),
            "reason_macro_f1": round(float(reason_f1_m), 4),
        },
    }
    (ARTIFACTS_DIR / "run_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "metrics_report.txt").write_text(
        classification_report(y_test, y_pred_sent, zero_division=0) + "\n--- NEGATIVE REASON ---\n" + reason_report,
        encoding="utf-8",
    )

    # 5. Interactive HTML report with sorting & pagination
    sample_df = out_df.head(max(25, args.sample_rows))
    airlines = sorted(sample_df["Airline"].dropna().unique())
    airline_opts = "".join(f'<option value="{html.escape(str(a))}">{html.escape(str(a))}</option>' for a in airlines)

    rows_html = "\n".join(
        f'<tr data-airline="{html.escape(str(r["Airline"]))}" '
        f'data-sentiment="{html.escape(str(r["Sentiment"]))}" '
        f'data-urgency="{html.escape(str(r["Urgency"]))}" '
        f'data-queue="{html.escape(str(r["Queue"]))}" '
        f'data-conf="{r["Confidence"]}" '
        f'data-repeat="{r["Repeat_Count"]}">'
        f'<td>{html.escape(str(r["Airline"]))}</td>'
        f'<td>{html.escape(str(r["Message"]))}</td>'
        f'<td>{html.escape(str(r["Sentiment"]))}</td>'
        f'<td>{html.escape(str(r["Issue"]))}</td>'
        f'<td><span class="badge u-{html.escape(str(r["Urgency"]).lower())}">{html.escape(str(r["Urgency"]))}</span></td>'
        f'<td>{html.escape(str(r["SLA"]))}</td>'
        f'<td>{r["Confidence"]}%</td>'
        f'<td>{r["Repeat_Count"]}x</td>'
        f'<td><span class="badge q-{html.escape(str(r["Queue"]).lower().replace(" ", "-"))}">{html.escape(str(r["Queue"]))}</span></td>'
        f'<td>{html.escape(str(r["Draft_Action"]))}</td>'
        f"</tr>"
        for _, r in sample_df.iterrows()
    )

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Airline Customer Support Triage Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; background: #f4f6f9; color: #111827; }}
    .nav {{ position: sticky; top: 0; background: #111827; color: #fff; padding: 12px 18px; border-radius: 10px; display: flex; gap: 18px; z-index: 10; margin-bottom: 18px; }}
    .nav a {{ color: #e5e7eb; text-decoration: none; font-size: 13px; font-weight: 600; }}
    .cards {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 18px 0; }}
    .card {{ background: #fff; padding: 14px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    .card .label {{ font-size: 12px; color: #6b7280; }}
    .card .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .summary {{ background: #fff; padding: 14px 18px; border-left: 4px solid #2563eb; border-radius: 8px; margin: 16px 0; box-shadow: 0 1px 4px rgba(0,0,0,0.06); }}
    .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin: 18px 0; }}
    .grid img {{ width: 100%; background: #fff; border-radius: 10px; padding: 8px; box-sizing: border-box; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 14px 0; align-items: center; }}
    select, input, button {{ padding: 8px 10px; border-radius: 8px; border: 1px solid #d1d5db; font-size: 13px; background: #fff; }}
    button {{ background: #111827; color: #fff; border: none; cursor: pointer; }}
    button.secondary {{ background: #e5e7eb; color: #111827; }}
    .count {{ font-size: 13px; color: #4b5563; margin-left: auto; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; font-size: 12px; }}
    th {{ background: #111827; color: #fff; cursor: pointer; user-select: none; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }}
    .u-high {{ background: #fee2e2; color: #991b1b; }}
    .u-medium {{ background: #fef3c7; color: #92400e; }}
    .u-low {{ background: #e0f2fe; color: #075985; }}
    .q-auto-route {{ background: #dcfce7; color: #166534; }}
    .q-human-review {{ background: #ede9fe; color: #5b21b6; }}
    .pager {{ display: flex; gap: 10px; align-items: center; margin-top: 12px; }}
    .note {{ background: #fff; padding: 14px 16px; border-radius: 10px; margin-top: 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); font-size: 13px; }}
  </style>
</head>
<body>
  <div class="nav">
    <a href="#overview">Overview</a>
    <a href="#charts">Charts (8)</a>
    <a href="#queue">Interactive Queue</a>
    <a href="#model-card">Model Card</a>
  </div>

  <section id="overview">
    <h1>Airline Customer Support &amp; Feedback Triage Assistant</h1>
    <p>Analyzed <strong>{len(out_df):,}</strong> tweets | High-urgency: <strong>{high_urg_pct:.1f}%</strong> | Generated: <strong>{run_ts}</strong></p>

    <div class="cards">
      <div class="card"><div class="label">LogReg (Macro F1)</div><div class="val">{sent_acc:.2%} <span style="font-size:12px;color:#6b7280">({sent_f1_m:.2f})</span></div></div>
      <div class="card"><div class="label">LinearSVC (Macro F1)</div><div class="val">{svc_acc:.2%} <span style="font-size:12px;color:#6b7280">({svc_f1_m:.2f})</span></div></div>
      <div class="card"><div class="label">MultinomialNB (Macro F1)</div><div class="val">{nb_acc:.2%} <span style="font-size:12px;color:#6b7280">({nb_f1_m:.2f})</span></div></div>
      <div class="card"><div class="label">Reason Acc (Weighted F1)</div><div class="val">{reason_acc:.2%} <span style="font-size:12px;color:#6b7280">({reason_f1_w:.2f})</span></div></div>
      <div class="card"><div class="label">Human Review Share</div><div class="val">{review_pct:.1f}%</div></div>
    </div>

    <div class="summary">
      <strong>Executive Triage Brief</strong>
      <ul>
        <li>Highest negative complaint volume: <strong>{html.escape(str(top_airline))}</strong>.</li>
        <li>Leading negative issue category: <strong>{html.escape(str(top_issue))}</strong>.</li>
        <li>Baseline dummy accuracy: <strong>{dummy_acc:.2%}</strong>; <strong>{review_pct:.1f}%</strong> of tickets route to Human Review.</li>
      </ul>
    </div>
  </section>

  <section id="charts">
    <h2>Visualizations &amp; Explainability</h2>
    <div class="grid">
      <img src="1_sentiment_distribution.png" alt="Sentiment Distribution" />
      <img src="2_top_negative_issues.png" alt="Top Negative Issues" />
      <img src="3_urgency_breakdown.png" alt="Urgency Breakdown" />
      <img src="4_complaints_by_airline.png" alt="Complaints by Airline" />
      <img src="5_airline_issue_heatmap.png" alt="Airline vs Top Negative Issues" />
      <img src="6_sentiment_confusion_matrix.png" alt="Sentiment Confusion Matrix" />
      <img src="7_top_tfidf_drivers.png" alt="Top TF-IDF Drivers" />
      <img src="8_queue_urgency_stacked.png" alt="Urgency vs Routing Queue" />
    </div>
  </section>

  <section id="queue">
    <h2>Interactive Triage Queue (Embedded Sample: {len(sample_df)} Rows)</h2>
    <div class="controls">
      <select id="fAirline"><option value="">All Airlines</option>{airline_opts}</select>
      <select id="fSentiment"><option value="">All Sentiments</option><option value="negative">negative</option><option value="neutral">neutral</option><option value="positive">positive</option></select>
      <select id="fUrgency"><option value="">All Urgencies</option><option value="High">High</option><option value="Medium">Medium</option><option value="Low">Low</option></select>
      <select id="fQueue"><option value="">All Queues</option><option value="Auto-Route">Auto-Route</option><option value="Human Review">Human Review</option></select>
      <select id="pageSize"><option value="25" selected>25 / page</option><option value="50">50 / page</option><option value="100">100 / page</option></select>
      <label style="font-size:13px;">Min Conf: <span id="confVal">0%</span> <input id="fConf" type="range" min="0" max="95" step="5" value="0" /></label>
      <input id="fSearch" type="text" placeholder="Search tweet text..." />
      <button type="button" class="secondary" onclick="resetFilters()">Reset</button>
      <button type="button" onclick="exportFiltered()">Download Filtered CSV</button>
      <span class="count" id="rowCount"></span>
    </div>

    <table id="triageTable">
      <thead>
        <tr>
          <th data-col="0">Airline</th>
          <th data-col="1">Message</th>
          <th data-col="2">Sentiment</th>
          <th data-col="3">Issue</th>
          <th data-col="4">Urgency</th>
          <th data-col="5">SLA</th>
          <th data-col="6" data-num="1">Confidence</th>
          <th data-col="7" data-num="1">Repeats</th>
          <th data-col="8">Queue</th>
          <th data-col="9">Draft Action</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
    <div class="pager">
      <button type="button" class="secondary" onclick="changePage(-1)">Prev</button>
      <span id="pageInfo" style="font-size:13px;"></span>
      <button type="button" class="secondary" onclick="changePage(1)">Next</button>
    </div>
  </section>

  <section id="model-card" class="note">
    <h2 style="margin-top:0;">Model Card &amp; Artifacts</h2>
    <p>Persisted pipelines &amp; audit logs saved under <code>artifacts/</code> (<code>sentiment_pipeline.joblib</code>, <code>reason_pipeline.joblib</code>, <code>run_summary.json</code>, <code>metrics_report.txt</code>).</p>
  </section>

  <script>
    let page = 1;
    let sortCol = -1;
    let sortAsc = true;
    const filterIds = ["fAirline", "fSentiment", "fUrgency", "fQueue", "fConf", "fSearch", "pageSize"];

    function getFilteredRows() {{
      const a = document.getElementById("fAirline").value;
      const s = document.getElementById("fSentiment").value;
      const u = document.getElementById("fUrgency").value;
      const q = document.getElementById("fQueue").value;
      const minConf = parseFloat(document.getElementById("fConf").value || "0");
      const txt = document.getElementById("fSearch").value.toLowerCase();
      document.getElementById("confVal").textContent = minConf + "%";
      return Array.from(document.querySelectorAll("#triageTable tbody tr")).filter(tr => {{
        const conf = parseFloat(tr.dataset.conf || "0");
        return (!a || tr.dataset.airline === a)
          && (!s || tr.dataset.sentiment === s)
          && (!u || tr.dataset.urgency === u)
          && (!q || tr.dataset.queue === q)
          && (conf >= minConf)
          && (!txt || tr.textContent.toLowerCase().includes(txt));
      }});
    }}

    function renderTable() {{
      const tbody = document.querySelector("#triageTable tbody");
      const allRows = Array.from(tbody.querySelectorAll("tr"));
      if (sortCol >= 0) {{
        const th = document.querySelector(`#triageTable th[data-col="${{sortCol}}"]`);
        const isNum = th && th.dataset.num === "1";
        allRows.sort((r1, r2) => {{
          const t1 = r1.children[sortCol].textContent.replace(/[%x]/g, "").trim();
          const t2 = r2.children[sortCol].textContent.replace(/[%x]/g, "").trim();
          const cmp = isNum ? (parseFloat(t1) - parseFloat(t2)) : t1.localeCompare(t2);
          return sortAsc ? cmp : -cmp;
        }});
        allRows.forEach(r => tbody.appendChild(r));
      }}
      const filtered = getFilteredRows();
      const size = parseInt(document.getElementById("pageSize").value, 10);
      const totalPages = Math.max(1, Math.ceil(filtered.length / size));
      if (page > totalPages) page = totalPages;
      const start = (page - 1) * size;
      const end = start + size;
      const visibleSet = new Set(filtered.slice(start, end));
      allRows.forEach(r => {{ r.style.display = visibleSet.has(r) ? "" : "none"; }});
      document.getElementById("rowCount").textContent = `Matched ${{filtered.length}} of ${{allRows.length}} rows`;
      document.getElementById("pageInfo").textContent = `Page ${{page}} of ${{totalPages}}`;
    }}

    function changePage(delta) {{ page = Math.max(1, page + delta); renderTable(); }}
    function resetFilters() {{
      ["fAirline","fSentiment","fUrgency","fQueue","fSearch"].forEach(id => document.getElementById(id).value = "");
      document.getElementById("fConf").value = "0";
      page = 1;
      renderTable();
    }}
    filterIds.forEach(id => document.getElementById(id).addEventListener("input", () => {{ page = 1; renderTable(); }}));
    document.querySelectorAll("#triageTable th[data-col]").forEach(th => {{
      th.addEventListener("click", () => {{
        const col = parseInt(th.dataset.col, 10);
        sortAsc = (sortCol === col) ? !sortAsc : true;
        sortCol = col;
        renderTable();
      }});
    }});

    function exportFiltered() {{
      const headers = ["Airline","Message","Sentiment","Issue","Urgency","SLA","Confidence","Repeats","Queue","Draft Action"];
      const rows = [headers];
      getFilteredRows().forEach(tr => {{
        const cells = Array.from(tr.children).map(td => '"' + td.textContent.trim().replace(/"/g, '""') + '"');
        rows.push(cells);
      }});
      const blob = new Blob([rows.map(r => r.join(",")).join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "filtered_triage.csv";
      a.click();
      URL.revokeObjectURL(url);
    }}
    renderTable();
  </script>
</body>
</html>
"""

    report_path = (BASE_DIR / "report.html").resolve()
    report_path.write_text(report_html, encoding="utf-8")

    if not args.no_open:
        chrome_paths = [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        ]
        chrome_exe = next((p for p in chrome_paths if p.exists()), None)
        if chrome_exe:
            webbrowser.register("chrome", None, webbrowser.BackgroundBrowser(str(chrome_exe)))
            webbrowser.get("chrome").open(report_path.as_uri())
        else:
            webbrowser.open(report_path.as_uri())

    print(f"Dummy: {dummy_acc:.2%} | LogReg: {sent_acc:.2%} | LinearSVC: {svc_acc:.2%} | NB: {nb_acc:.2%}")
    print(f"Reason Acc: {reason_acc:.2%} (Macro F1: {reason_f1_m:.2f}) | Saved artifacts/ + {report_path.name}")


if __name__ == "__main__":
    main()