import base64
from pathlib import Path
import streamlit as st
from ui_shared import apply_aurora_theme

st.set_page_config(page_title="APP | AeroTriage AI", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")
apply_aurora_theme()

BASE_DIR = Path(__file__).resolve().parent
banner_path = next((p for p in [BASE_DIR / "assets" / "hero_banner.png", BASE_DIR / "hero_banner.png"] if p.exists()), None)

SVG_BANNER = (
    '<svg viewBox="0 0 1200 260" width="100%" xmlns="http://www.w3.org/2000/svg" '
    'style="border-radius:20px;display:block;border:1px solid rgba(56,189,248,0.4);">'
    '<defs><linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#0b132b"/><stop offset="55%" stop-color="#172a54"/><stop offset="100%" stop-color="#090d16"/>'
    '</linearGradient></defs><rect width="1200" height="260" fill="url(#bg)"/>'
    '<circle cx="980" cy="120" r="140" fill="#38bdf8" fill-opacity="0.14"/>'
    '<text x="56" y="102" fill="#38bdf8" font-family="Inter, Arial, sans-serif" font-size="15" font-weight="700" letter-spacing="3">APP • AURORA SUITE</text>'
    '<text x="56" y="158" fill="#ffffff" font-family="Inter, Arial, sans-serif" font-size="42" font-weight="800">Airline Support &amp; Feedback Triage</text>'
    '<text x="56" y="202" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="18">Select a workspace below to jump straight in.</text></svg>'
)

if banner_path is not None:
    b64 = base64.b64encode(banner_path.read_bytes()).decode("ascii")
    banner_html = f'<img src="data:image/png;base64,{b64}" style="width:100%;max-height:290px;object-fit:cover;border-radius:20px;border:1px solid rgba(56,189,248,0.4);box-shadow:0 18px 44px rgba(0,0,0,0.5);" />'
else:
    banner_html = SVG_BANNER

st.markdown(f'<div style="max-width:1060px;margin:0.8rem auto 1.4rem auto;">{banner_html}</div>', unsafe_allow_html=True)

pages = sorted((BASE_DIR / "pages").glob("*.py"))
triage_page = next((p for p in pages if "triage" in p.stem.lower() or "1_" in p.stem.lower()), pages[0] if pages else None)
bench_page = next((p for p in pages if "bench" in p.stem.lower() or "3_" in p.stem.lower()), pages[-1] if pages else None)

st.markdown(
    '<style>'
    '.nav-card{background:linear-gradient(145deg,rgba(30,41,59,0.92),rgba(15,23,42,0.98));'
    'border:1px solid rgba(56,189,248,0.32);border-radius:16px;padding:18px 18px 10px 18px;margin-bottom:10px;}'
    '.nav-title{font-size:1.15rem;font-weight:800;color:#ffffff;margin:0 0 6px 0;}'
    '.nav-desc{font-size:0.9rem;color:#cbd5e1;margin:0 0 12px 0;}'
    '</style>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3, gap="large")
with c1:
    st.markdown('<div class="nav-card"><div class="nav-title">💬 Live Triage</div><div class="nav-desc">Inspect single tickets or run CSV/TXT/PDF batch triage.</div></div>', unsafe_allow_html=True)
    if triage_page and st.button("Go to Live Triage →", use_container_width=True, key="btn_triage"):
        st.switch_page(f"pages/{triage_page.name}")
with c2:
    st.markdown('<div class="nav-card"><div class="nav-title">📊 Benchmarks</div><div class="nav-desc">View 8 benchmark charts and resolution summary tables.</div></div>', unsafe_allow_html=True)
    if bench_page and st.button("Go to Benchmarks →", use_container_width=True, key="btn_bench"):
        st.switch_page(f"pages/{bench_page.name}")
with c3:
    st.markdown('<div class="nav-card"><div class="nav-title">⚡ Fast Replies</div><div class="nav-desc">Open the triage inspector for instant agent reply drafts.</div></div>', unsafe_allow_html=True)
    if triage_page and st.button("Go to Fast Replies →", use_container_width=True, key="btn_replies"):
        st.session_state["focus_replies"] = True
        st.switch_page(f"pages/{triage_page.name}")

# Hide Routing sidebar label
st.markdown(
    """
    <script>
    const hideRouting = () => {
        document.querySelectorAll('[data-testid="stSidebar"] *').forEach(el => {
            if (el.children.length === 0 && /routing|auto-route confidence/i.test(el.textContent || '')) {
                const box = el.closest('[data-testid="stVerticalBlock"], .element-container, div');
                if (box) box.style.display = 'none';
            }
        });
    };
    hideRouting();
    setTimeout(hideRouting, 400);
    </script>
    """,
    unsafe_allow_html=True,
)
