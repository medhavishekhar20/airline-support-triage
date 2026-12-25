import pandas as pd
import streamlit as st

from ui_shared import (
    PRESETS,
    apply_aurora_theme,
    find_sample_csv,
    get_metrics,
    load_models,
    parse_upload,
    score_batch,
    top_words,
)

st.set_page_config(page_title="Airline Triage AI", page_icon="✈️", layout="wide")
apply_aurora_theme()

sent_pipe, reason_pipe = load_models()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` first.")
    st.stop()

m = get_metrics()
st.markdown(
    f"""
    <div class="aurora-hero">
        <div class="aurora-kicker">✈️ NLP + GenAI Command Center</div>
        <h1 class="aurora-title">Airline Support &amp; Feedback Triage</h1>
        <p class="aurora-sub">
            Instant mood detection, priority sorting, reply deadlines (SLA), and human-review safety nets — split cleanly across pages in the sidebar.
        </p>
    </div>

    <div class="kpi-grid">
        <div class="kpi-glass">
            <div class="kpi-label">Model Accuracy</div>
            <div class="kpi-val">{m['svc']:.2f}%</div>
            <div class="kpi-sub">Linear SVC (+{m['lift']:.2f}% vs baseline)</div>
        </div>
        <div class="kpi-glass rose">
            <div class="kpi-label">High Urgency</div>
            <div class="kpi-val">30.9%</div>
            <div class="kpi-sub">Reply target ≤ 15 min</div>
        </div>
        <div class="kpi-glass amber">
            <div class="kpi-label">Human Review</div>
            <div class="kpi-val">34.6%</div>
            <div class="kpi-sub">Low-confidence safety net</div>
        </div>
        <div class="kpi-glass mint">
            <div class="kpi-label">Benchmark Size</div>
            <div class="kpi-val">14,640</div>
            <div class="kpi-sub">Tweets · 6 US airlines</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("msg_input", "")
st.session_state.setdefault("loaded_sample", False)

def pick_preset(txt: str):
    st.session_state.msg_input = txt
    st.session_state.loaded_sample = False

def load_sample():
    st.session_state.loaded_sample = True
    st.session_state.msg_input = ""

left, right = st.columns([1.25, 1], gap="large")
with left:
    st.subheader("💬 Test One Message")
    st.text_area("Paste feedback or click a preset below", key="msg_input", height=96, placeholder="e.g. Flight cancelled overnight and luggage is missing...")
    b1, b2, b3 = st.columns(3)
    for col, (label, txt) in zip((b1, b2, b3), PRESETS.items()):
        col.button(label, use_container_width=True, on_click=pick_preset, args=(txt,))

with right:
    st.subheader("📂 Load Dataset")
    upload = st.file_uploader("Upload CSV / TXT / PDF", type=["csv", "txt", "pdf"])
    sample_path = find_sample_csv()
    st.button("⚡ Load 14,640 Sample Tweets", disabled=sample_path is None, use_container_width=True, on_click=load_sample)

df_in, mode = None, "none"
if upload is not None:
    df_in, mode = parse_upload(upload.name, upload.getvalue()), "batch"
elif st.session_state.loaded_sample and sample_path is not None:
    df_in, mode = parse_upload(sample_path.name, sample_path.read_bytes()), "batch"
elif st.session_state.msg_input.strip():
    df_in, mode = pd.DataFrame({"Source": ["Single Check"], "Message": [st.session_state.msg_input.strip()]}), "single"

if df_in is not None and not df_in.empty:
    scored = score_batch(df_in, sent_pipe, reason_pipe)
    st.session_state["triage_df"] = scored

    if mode == "single":
        r = scored.iloc[0]
        sent = str(r["Sentiment"]).lower()
        pill_cls = "pill-neg" if sent == "negative" else ("pill-pos" if sent == "positive" else "pill-neu")

        st.markdown(
            f'<div class="verdict-card {sent}"><span class="status-pill {pill_cls}">{sent.upper()}</span> &nbsp; <strong>Confidence: {r["Confidence"]:.1f}%</strong></div>',
            unsafe_allow_html=True,
        )
        st.progress(min(max(float(r["Confidence"]) / 100.0, 0.0), 1.0))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mood", sent.title())
        c2.metric("Issue", str(r["Issue"]))
        c3.metric("Reply SLA", f"{r['Urgency']} · {r['SLA']}")
        c4.metric("Queue", str(r["Queue"]))

        words = top_words(sent_pipe, r["Message"])
        if words:
            st.markdown("**Key trigger words:** " + "".join(f'<span class="driver-chip">{w} ({v:+.2f})</span>' for w, v in words), unsafe_allow_html=True)

        st.markdown("**Suggested Reply for Support Staff**")
        st.code(str(r["Reply"]), language=None)
    else:
        st.success(f"✅ Scored **{len(scored):,}** rows! Open **Queue**, **SLA Simulator**, or **Model Audit** in the left sidebar.")