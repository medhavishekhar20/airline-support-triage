import streamlit as st
from ui_shared import apply_editorial_theme

st.set_page_config(page_title="Queue", page_icon="📋", layout="wide")
apply_editorial_theme()

st.markdown('<div class="desk-header"><div><div class="desk-kicker">Filtered Tickets</div><h1 class="desk-title">Queue</h1></div></div>', unsafe_allow_html=True)
df = st.session_state.get("triage_df")
if df is None or df.empty:
    st.info("Load data on **Triage Desk** first.")
    st.stop()

f1, f2, f3, f4 = st.columns(4)
s = f1.multiselect("Mood", sorted(df["Sentiment"].unique()), default=sorted(df["Sentiment"].unique()))
u = f2.multiselect("Urgency", sorted(df["Urgency"].unique()), default=sorted(df["Urgency"].unique()))
q = f3.multiselect("Queue", sorted(df["Queue"].unique()), default=sorted(df["Queue"].unique()))
kw = f4.text_input("Search").strip().lower()

view = df[df["Sentiment"].isin(s) & df["Urgency"].isin(u) & df["Queue"].isin(q)]
if kw:
    view = view[view["Message"].str.lower().str.contains(kw, na=False) | view["Issue"].str.lower().str.contains(kw, na=False)]

st.dataframe(view, use_container_width=True, hide_index=True)
st.download_button("Export CSV", view.to_csv(index=False).encode("utf-8"), "queue.csv", "text/csv")