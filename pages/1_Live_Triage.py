"""Live Triage page: test one message or score a whole file."""
import html
import io
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ui_shared import apply_aurora_theme

st.set_page_config(page_title="Live Triage | AeroTriage AI", page_icon="💬", layout="wide")
apply_aurora_theme()

ROOT = Path(__file__).resolve().parent.parent
SENT_COLOR = {"negative": "#f87171", "neutral": "#94a3b8", "positive": "#4ade80"}
URG_COLOR = {"High": "#f87171", "Medium": "#fbbf24", "Low": "#38bdf8"}
SLA = {"High": "15 min", "Medium": "4 hours", "Low": "24 hours"}
HIGH_ISSUES = {"Cancelled Flight", "Lost Luggage"}
URGENT_WORDS = r"\b(?:stranded|stuck|urgent|emergency|asap|immediately|unacceptable|worst)\b"

ACTIONS = {
    "Customer Service Issue": "I have assigned a named agent who will call you back personally.",
    "Late Flight": "Here is the latest status of your flight, and we can rebook you or arrange meals if the delay continues.",
    "Cancelled Flight": "We are moving you to the next available flight, or you can choose a full refund.",
    "Lost Luggage": "We have opened a baggage trace and will send you the reference number and delivery updates.",
    "Flight Attendant Complaints": "Your feedback has gone to our cabin-crew quality team for review.",
    "Flight Booking Problems": "We will fix your booking, waive any change fees and send a new confirmation.",
    "Bad Flight": "We would like to make this right and are adding a goodwill gesture to your account.",
    "Damaged Luggage": "We have logged a damage claim and will arrange repair or compensation.",
    "Food and Beverages": "We have passed your feedback to our catering team and added a small goodwill credit.",
    "longlines": "We are reviewing staffing at that desk to cut waiting times.",
}

PRESETS = {
    "🚨 Urgent Lost Bag": "My bag is lost and I am stranded in Chicago with no clothes or medicine. Please help immediately!",
    "😏 Tricky Sarcasm": "Great, another two hour delay. Thanks so much for ruining my weekend again.",
    "💚 Happy Rider": "Fantastic crew on my flight today, super friendly and we landed early. Thank you!",
}


def block(s: str) -> str:
    """Remove leading spaces from every line so Streamlit never treats the HTML as a code block."""
    return "".join(line.strip() for line in s.strip().splitlines())


# ------------------------------------------------------------------ models
def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"@\w+|https?://\S+|#", " ", t)
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _find(name: str):
    for folder in (ROOT / "artifacts", ROOT):
        p = folder / name
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Loading models...")
def load_pipes():
    s, r = _find("sentiment_pipeline.joblib"), _find("reason_pipeline.joblib")
    if s is None or r is None:
        return None, None
    return joblib.load(s), joblib.load(r)


def proba(pipe, texts):
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(texts)
        except Exception:
            pass
    d = np.atleast_2d(pipe.decision_function(texts))
    if d.shape[0] != len(texts):
        d = d.reshape(len(texts), -1)
    z = d * 3.0
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def parts(pipe):
    vec = clf = None
    for step in (s for _, s in pipe.steps):
        if hasattr(step, "get_feature_names_out") and hasattr(step, "transform"):
            vec = step
        if hasattr(step, "coef_"):
            clf = step
    return vec, clf


def key_words(pipe, text, n=8):
    """Words that pushed the model toward its answer."""
    try:
        vec, clf = parts(pipe)
        c = clean_text(text)
        x = vec.transform([c])
        label = pipe.predict([c])[0]
        classes = list(clf.classes_)
        coef = clf.coef_[classes.index(label)] if clf.coef_.ndim > 1 else clf.coef_[0]
        names = vec.get_feature_names_out()
        out = [(str(names[i]), float(x[0, i] * coef[i])) for i in x.nonzero()[1]]
        out.sort(key=lambda t: abs(t[1]), reverse=True)
        return out[:n]
    except Exception:
        return []


def triage(texts, sent_pipe, reason_pipe, threshold):
    texts = [str(t) for t in texts]
    cleaned = [clean_text(t) for t in texts]
    sp = proba(sent_pipe, cleaned)
    rp = proba(reason_pipe, cleaned)
    s_cls, r_cls = np.array(sent_pipe.classes_), np.array(reason_pipe.classes_)
    sentiment = s_cls[sp.argmax(1)]
    issue = r_cls[rp.argmax(1)]
    neg = sentiment == "negative"
    conf = np.where(neg, (sp.max(1) + rp.max(1)) / 2, sp.max(1))
    urgent_kw = np.array([bool(re.search(URGENT_WORDS, c)) for c in cleaned])

    urgency = np.where(neg, "Medium", "Low").astype(object)
    urgency[neg & (np.isin(issue, list(HIGH_ISSUES)) | urgent_kw)] = "High"
    df = pd.DataFrame(
        {
            "Message": texts,
            "Sentiment": sentiment,
            "Issue": np.where(neg, issue, "None"),
            "Urgency": urgency,
            "SLA": [SLA[u] for u in urgency],
            "Confidence": conf.round(3),
            "Queue": np.where(conf >= threshold, "Auto-Route", "Human Review"),
        }
    )
    return df, sp, rp, s_cls, r_cls


def draft_reply(sentiment, issue, urgency):
    if sentiment == "positive":
        return "Hi, thank you so much for the kind words! We will share them with the crew. We hope to see you on board again soon.\n\nBest regards,\nCustomer Support"
    if sentiment == "neutral":
        return "Hi, thanks for getting in touch. Could you share a few more details (flight number and date) so we can help you quickly?\n\nBest regards,\nCustomer Support"
    first = "Hi, I am really sorry about this experience."
    if urgency == "High":
        first += " We are treating your case as a priority and will reply within 15 minutes."
    action = ACTIONS.get(issue, "A member of our team is reviewing your case now.")
    return f"{first}\n\n{action}\n\nBest regards,\nCustomer Support"


def bars(labels, values, colors):
    rows = ""
    for lab, v, col in zip(labels, values, colors):
        rows += (
            f'<div class="bar-row"><span>{html.escape(str(lab))}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{v * 100:.0f}%;background:{col}"></div></div>'
            f"<span>{v * 100:.0f}%</span></div>"
        )
    return rows


def kpi(label, value, sub="", tone=""):
    return (
        f'<div class="kpi {tone}"><div class="l">{label}</div>'
        f'<div class="v">{html.escape(str(value))}</div><div class="s">{sub}</div></div>'
    )


# ------------------------------------------------------------------ page
sent_pipe, reason_pipe = load_pipes()

st.markdown(
    block(
        """
<div class="hero-box">
<div class="eyebrow">Live Triage</div>
<h1>Check a message or score a whole file</h1>
<p>Get sentiment, issue, urgency, reply deadline, routing and a ready-to-send reply draft.</p>
</div>
"""
    ),
    unsafe_allow_html=True,
)

if sent_pipe is None:
    st.error(
        "Model files not found. Put `sentiment_pipeline.joblib` and `reason_pipeline.joblib` "
        "inside the `artifacts` folder (run `python triage_app.py` once to create them)."
    )
    st.stop()

with st.sidebar:
    st.markdown("### ⚙️ Routing")
    threshold = st.slider("Auto-route confidence", 0.50, 0.95, 0.70, 0.05,
                          help="Below this, the ticket goes to a human.")

tab1, tab2 = st.tabs(["💬 Test one message", "📂 Score a file"])

# ---------------------------------------------------------------- tab 1
with tab1:
    if "msg" not in st.session_state:
        st.session_state["msg"] = ""

    def set_msg(text):
        st.session_state["msg"] = text

    st.caption("Paste feedback or click a preset")
    cols = st.columns(len(PRESETS))
    for col, (name, text) in zip(cols, PRESETS.items()):
        col.button(name, on_click=set_msg, args=(text,), key=f"preset_{name}", use_container_width=True)

    st.text_area("Customer message", key="msg", height=110,
                 placeholder="e.g. Flight cancelled overnight and luggage is missing...")
    msg = st.session_state["msg"].strip()

    if not msg:
        st.info("Type a message or pick a preset to see the triage result.")
    else:
        df, sp, rp, s_cls, r_cls = triage([msg], sent_pipe, reason_pipe, threshold)
        r = df.iloc[0]
        tone = {"negative": "red", "neutral": "indigo", "positive": "green"}[r["Sentiment"]]
        utone = {"High": "red", "Medium": "amber", "Low": ""}[r["Urgency"]]
        qtone = "green" if r["Queue"] == "Auto-Route" else "indigo"
        st.markdown(
            block(
                '<div class="kpi-grid">'
                + kpi("Sentiment", str(r["Sentiment"]).title(), "", tone)
                + kpi("Issue", r["Issue"], "", "indigo")
                + kpi("Urgency", r["Urgency"], f"Reply within {r['SLA']}", utone)
                + kpi("Route", r["Queue"], f"Confidence {r['Confidence'] * 100:.0f}%", qtone)
                + "</div>"
            ),
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)
        with left:
            st.markdown("#### How sure is the model?")
            order = [c for c in ["negative", "neutral", "positive"] if c in list(s_cls)]
            vals = [float(sp[0][list(s_cls).index(c)]) for c in order]
            st.markdown(block(bars(order, vals, [SENT_COLOR[c] for c in order])), unsafe_allow_html=True)
            if r["Sentiment"] == "negative":
                top = np.argsort(rp[0])[::-1][:3]
                st.markdown("**Most likely issues**")
                st.markdown(
                    block(bars([r_cls[i] for i in top], [float(rp[0][i]) for i in top], ["#38bdf8"] * 3)),
                    unsafe_allow_html=True,
                )
        with right:
            st.markdown("#### Words that drove the result")
            words = key_words(sent_pipe, msg)
            if words:
                st.markdown(
                    block("".join(
                        f'<span class="chip {"neg" if w < 0 else "pos"}">{html.escape(t)}</span>' for t, w in words
                    )),
                    unsafe_allow_html=True,
                )
                st.caption("Each word shows what pushed the model toward its answer.")
            else:
                st.caption("No word explanation is available for this model.")

        st.markdown("#### ✉️ Suggested reply")
        draft = draft_reply(r["Sentiment"], r["Issue"], r["Urgency"])
        st.markdown(
            f'<div class="result-box">{html.escape(draft).replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )
        st.caption("A draft only. A support agent should review it before sending.")
        st.download_button("⬇️ Download reply (.txt)", draft.encode("utf-8"), "reply.txt", "text/plain")

# ---------------------------------------------------------------- tab 2
with tab2:
    up = st.file_uploader("Upload CSV, TXT or PDF", type=["csv", "txt", "pdf"])
    sample = next((p for p in [ROOT / "Tweets.csv", ROOT / "data" / "Tweets.csv"] if p.exists()), None)
    use_sample = False
    if sample is not None:
        use_sample = st.button("⚡ Use 300 sample tweets", key="sample_btn")
    if use_sample:
        st.session_state["file_texts"] = pd.read_csv(sample)["text"].dropna().astype(str).head(300).tolist()
    elif up is not None:
        name = up.name.lower()
        texts = []
        try:
            if name.endswith(".csv"):
                raw = pd.read_csv(up)
                guess = next((c for c in raw.columns if c.lower() in ("text", "message", "feedback", "review", "comment")), raw.columns[0])
                col = st.selectbox("Which column has the messages?", list(raw.columns), index=list(raw.columns).index(guess))
                texts = raw[col].dropna().astype(str).tolist()
            elif name.endswith(".txt"):
                texts = [l.strip() for l in up.read().decode("utf-8", "ignore").splitlines() if l.strip()]
            else:
                from pypdf import PdfReader

                pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(up.read())).pages]
                texts = [l.strip() for l in "\n".join(pages).splitlines() if len(l.strip()) > 15]
        except ImportError:
            st.error("PDF support needs `pypdf`. Run `pip install pypdf`.")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
        st.session_state["file_texts"] = texts

    texts = st.session_state.get("file_texts", [])
    if not texts:
        st.info("Upload a file or use the sample to score many messages at once.")
    else:
        texts = texts[:5000]
        df, *_ = triage(texts, sent_pipe, reason_pipe, threshold)
        n = len(df)
        st.markdown(
            block(
                '<div class="kpi-grid">'
                + kpi("Messages", f"{n:,}", "scored")
                + kpi("Complaints", f"{(df.Sentiment == 'negative').mean() * 100:.0f}%", "negative", "red")
                + kpi("High urgency", f"{(df.Urgency == 'High').mean() * 100:.0f}%", "reply within 15 min", "amber")
                + kpi("Human review", f"{(df.Queue == 'Human Review').mean() * 100:.0f}%", "low confidence", "indigo")
                + "</div>"
            ),
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        try:
            import plotly.express as px

            def chart(frame, x, y, color_map=None, horizontal=False):
                f = px.bar(frame, x=y if horizontal else x, y=x if horizontal else y, color=x if color_map else None,
                           color_discrete_map=color_map, text=y if not horizontal else None,
                           orientation="h" if horizontal else "v")
                if horizontal:
                    f.update_traces(text=frame[y], textposition="outside")
                f.update_layout(template="plotly_dark", font=dict(color="#e2e8f0"), title_font_color="#f8fafc", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                showlegend=False, height=300, margin=dict(l=10, r=10, t=40, b=10),
                                xaxis_title=None, yaxis_title=None)
                return f

            s = df.Sentiment.value_counts().reset_index(); s.columns = ["Sentiment", "Tweets"]
            u = df.Urgency.value_counts().reindex(["High", "Medium", "Low"]).fillna(0).reset_index(); u.columns = ["Urgency", "Tweets"]
            i = df[df.Sentiment == "negative"].Issue.value_counts().head(6).sort_values().reset_index(); i.columns = ["Issue", "Tweets"]
            c1.plotly_chart(chart(s, "Sentiment", "Tweets", SENT_COLOR).update_layout(title="Sentiment"), use_container_width=True, theme=None)
            c2.plotly_chart(chart(u, "Urgency", "Tweets", URG_COLOR).update_layout(title="Urgency"), use_container_width=True, theme=None)
            c3.plotly_chart(chart(i, "Issue", "Tweets", None, True).update_layout(title="Top issues"), use_container_width=True, theme=None)
        except ImportError:
            c1.bar_chart(df.Sentiment.value_counts())
            c2.bar_chart(df.Urgency.value_counts())
            c3.bar_chart(df[df.Sentiment == "negative"].Issue.value_counts().head(6))

        order = {"High": 0, "Medium": 1, "Low": 2}
        view = df.assign(_o=df.Urgency.map(order)).sort_values(["_o", "Confidence"], ascending=[True, False]).drop(columns="_o")
        st.dataframe(
            view, use_container_width=True, height=420, hide_index=True,
            column_config={
                "Message": st.column_config.TextColumn(width="large"),
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
            },
        )
        st.download_button("⬇️ Download scored file (CSV)", view.to_csv(index=False).encode("utf-8"),
                           "scored_feedback.csv", "text/csv")
