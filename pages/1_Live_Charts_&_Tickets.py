import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Live Charts & Tickets", page_icon="📈", layout="wide")
st.title("Live Charts & Scored Tickets")

scored = st.session_state.get("scored_df")
if scored is None or scored.empty:
    st.info("Load the sample CSV or upload a file on the **Home** page first.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Sentiment Mix**")
        fig, ax = plt.subplots(figsize=(5.5, 3))
        vc = scored["Sentiment"].value_counts()
        ax.bar(vc.index, vc.values, color=["#e11d48", "#64748b", "#10b981"][: len(vc)])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with c2:
    with st.container(border=True):
        st.markdown("**Urgency Breakdown**")
        fig, ax = plt.subplots(figsize=(5.5, 3))
        uv = scored["Urgency"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        ax.bar(uv.index, uv.values, color=["#dc2626", "#f59e0b", "#3b82f6"])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.dataframe(scored, use_container_width=True, hide_index=True)
st.download_button("Download CSV", scored.to_csv(index=False).encode("utf-8"), "triage_results.csv", "text/csv")