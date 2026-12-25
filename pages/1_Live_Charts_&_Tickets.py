import matplotlib.pyplot as plt
import streamlit as st
from ui_shared import apply_aurora_theme

st.set_page_config(page_title="Queue & Charts", page_icon="📊", layout="wide")
apply_aurora_theme()

st.markdown(
    '<div class="aurora-hero"><div class="aurora-kicker">Live Filtering &amp; Insights</div><h1 class="aurora-title">Queue &amp; Airline Breakdown</h1></div>',
    unsafe_allow_html=True,
)

df = st.session_state.get("triage_df")
if df is None or df.empty:
    st.info("Load the sample CSV or upload a file on the **Home** page first.")
    st.stop()

f1, f2, f3, f4 = st.columns(4)
s = f1.multiselect("Mood", sorted(df["Sentiment"].unique()), default=sorted(df["Sentiment"].unique()))
u = f2.multiselect("Urgency", sorted(df["Urgency"].unique()), default=sorted(df["Urgency"].unique()))
q = f3.multiselect("Queue", sorted(df["Queue"].unique()), default=sorted(df["Queue"].unique()))
kw = f4.text_input("Search text or issue").strip().lower()

view = df[df["Sentiment"].isin(s) & df["Urgency"].isin(u) & df["Queue"].isin(q)]
if kw:
    view = view[view["Message"].str.lower().str.contains(kw, na=False) | view["Issue"].str.lower().str.contains(kw, na=False)]

if view.empty:
    st.warning("No matching tickets.")
    st.stop()

# Dark styled charts
plt.rcParams.update({"figure.facecolor": "#0f172a", "axes.facecolor": "#0f172a", "text.color": "#e2e8f0", "axes.labelcolor": "#94a3b8", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1", "axes.edgecolor": "#334155"})
c1, c2 = st.columns(2)
with c1:
    st.subheader("Mood Mix")
    fig, ax = plt.subplots(figsize=(5.5, 3))
    vc = view["Sentiment"].value_counts()
    colors = {"negative": "#fb7185", "neutral": "#fbbf24", "positive": "#34d399"}
    ax.bar(vc.index, vc.values, color=[colors.get(k, "#818cf8") for k in vc.index], width=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with c2:
    st.subheader("Negative Complaints by Airline")
    neg = view[view["Sentiment"] == "negative"]["Source"].value_counts().head(6).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3))
    if not neg.empty:
        ax.barh(neg.index, neg.values, color="#818cf8", height=0.55)
    else:
        ax.text(0.5, 0.5, "No negative complaints", ha="center", va="center", color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.subheader(f"Filtered Tickets ({len(view):,})")
st.dataframe(view, use_container_width=True, hide_index=True)
st.download_button("⬇️ Download Filtered CSV", view.to_csv(index=False).encode("utf-8"), "filtered_queue.csv", "text/csv")