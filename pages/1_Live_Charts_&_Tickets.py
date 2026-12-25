import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Live Charts & Tickets", page_icon="📈", layout="wide")
st.title("Live Charts & Scored Tickets")

scored = st.session_state.get("scored_df")
if scored is None or scored.empty:
    st.info("Load the sample CSV or upload a file on the **Home** page first.")
    st.stop()

f1, f2, f3, f4 = st.columns(4)
sents = f1.multiselect("Sentiment", sorted(scored["Sentiment"].unique()), default=sorted(scored["Sentiment"].unique()))
urgs = f2.multiselect("Urgency", sorted(scored["Urgency"].unique()), default=sorted(scored["Urgency"].unique()))
queues = f3.multiselect("Queue", sorted(scored["Queue"].unique()), default=sorted(scored["Queue"].unique()))
query = f4.text_input("Search", placeholder="Keyword or issue").strip().lower()

filtered = scored[
    scored["Sentiment"].isin(sents)
    & scored["Urgency"].isin(urgs)
    & scored["Queue"].isin(queues)
].copy()
if query:
    filtered = filtered[
        filtered["Message"].str.lower().str.contains(query, na=False)
        | filtered["Issue"].str.lower().str.contains(query, na=False)
    ]

if filtered.empty:
    st.warning("No rows match these filters.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Sentiment Mix**")
        fig, ax = plt.subplots(figsize=(5.5, 3))
        vc = filtered["Sentiment"].value_counts()
        ax.bar(vc.index, vc.values, color=["#e11d48", "#64748b", "#10b981"][: len(vc)])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with c2:
    with st.container(border=True):
        st.markdown("**Urgency Breakdown**")
        fig, ax = plt.subplots(figsize=(5.5, 3))
        uv = filtered["Urgency"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        ax.bar(uv.index, uv.values, color=["#dc2626", "#f59e0b", "#3b82f6"])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.dataframe(filtered, use_container_width=True, hide_index=True)
st.download_button("Download CSV", filtered.to_csv(index=False).encode("utf-8"), "triage_results.csv", "text/csv")