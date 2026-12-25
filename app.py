import pandas as pd
import streamlit as st

from ui_shared import (
    PRESETS,
    apply_editorial_theme,
    find_sample_csv,
    get_metrics,
    load_models,
    parse_upload,
    score_batch,
    top_words,
)

st.set_page_config(page_title="Triage Desk", page_icon="✈️", layout="wide")
apply_editorial_theme()

sent_pipe, reason_pipe = load_models()
if sent_pipe is None:
    st.error("Missing `artifacts/sentiment_pipeline.joblib`. Run `py .\\triage_app.py --no-open` first.")
    st.stop()

m = get_metrics()
st.markdown(
    f"""
    <div class="desk-header">
        <div>
            <div class="desk-kicker">Airline Support · Priority Routing</div>
            <h1 class="desk-title">Triage Desk</h1>
        </div>
        <div style="text-align:right;font-size:0.88rem;color:#57534e;">
            <strong>{m['svc']:.2f}%</strong> accuracy (+{m['lift']:.2f}% vs baseline)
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

col_in, col_file = st.columns([1.25, 1], gap="large")
with col_in:
    st.text_area("Test one message", key="msg_input", height=96, placeholder="Paste a tweet or pick a preset...")
    b1, b2, b3 = st.columns(3)
    for col, (label, txt) in zip((b1, b2, b3), PRESETS.items()):
        col.button(label, use_container_width=True, on_click=pick_preset, args=(txt,))

with col_file:
    upload = st.file_uploader("Or upload CSV / TXT / PDF", type=["csv", "txt", "pdf"])
    sample_path = find_sample_csv()
    st.button("Load 14,640 Sample Tweets", disabled=sample_path is None, use_container_width=True, on_click=load_sample)

df_in = None
mode = "none"
if upload is not None:
    df_in = parse_upload(upload.name, upload.getvalue())
    mode = "batch"
elif st.session_state.loaded_sample and sample_path is not None:
    df_in = parse_upload(sample_path.name, sample_path.read_bytes())
    mode = "batch"
elif st.session_state.msg_input.strip():
    df_in = pd.DataFrame({"Source": ["Single Check"], "Message": [st.session_state.msg_input.strip()]})
    mode = "single"

if df_in is not None and not df_in.empty:
    scored = score_batch(df_in, sent_pipe, reason_pipe)
    st.session_state["triage_df"] = scored

    if mode == "single":
        r = scored.iloc[0]
        st.markdown('<div class="verdict-box">', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mood", str(r["Sentiment"]).title())
        c2.metric("Issue", str(r["Issue"]))
        c3.metric("Reply SLA", f"{r['Urgency']} · {r['SLA']}")
        c4.metric("Routing", str(r["Queue"]), delta=f"{r['Confidence']:.1f}% sure")
        words = top_words(sent_pipe, r["Message"])
        if words:
            st.markdown("Trigger words: " + "".join(f'<span class="chip">{w} ({v:+.2f})</span>' for w, v in words), unsafe_allow_html=True)
        st.caption("Draft reply for staff")
        st.code(str(r["Reply"]), language=None)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.success(f"Ready: {len(scored):,} rows loaded. Open **Queue**, **SLA Simulator**, or **Model Audit** in the sidebar.")