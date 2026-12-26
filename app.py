import base64
from pathlib import Path
import streamlit as st
from ui_shared import apply_aurora_theme

st.set_page_config(
    page_title="AeroTriage AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_aurora_theme()

BASE_DIR = Path(__file__).resolve().parent
banner_path = next(
    (p for p in [BASE_DIR / "assets" / "hero_banner.png", BASE_DIR / "hero_banner.png"] if p.exists()),
    None,
)

SVG_BANNER = (
    '<svg viewBox="0 0 1200 300" width="100%" xmlns="http://www.w3.org/2000/svg" '
    'style="border-radius:20px;display:block;border:1px solid rgba(56,189,248,0.35);">'
    '<defs>'
    '<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#0b132b"/>'
    '<stop offset="55%" stop-color="#162447"/>'
    '<stop offset="100%" stop-color="#090d16"/>'
    '</linearGradient>'
    '<radialGradient id="glow1" cx="72%" cy="35%" r="45%">'
    '<stop offset="0%" stop-color="#22d3ee" stop-opacity="0.45"/>'
    '<stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/>'
    '</radialGradient>'
    '</defs>'
    '<rect width="1200" height="300" fill="url(#bg)"/>'
    '<rect width="1200" height="300" fill="url(#glow1)"/>'
    '<path d="M0 235 Q320 135 620 198 T1200 105" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-opacity="0.55"/>'
    '<g transform="translate(860,115) rotate(-14)" fill="#e0f2fe" opacity="0.92">'
    '<path d="M180 28 L125 36 L68 4 L52 6 L88 42 L34 50 L10 32 L0 34 L16 60 L0 86 L10 88 L34 70 L88 78 L52 114 L68 116 L125 84 L180 92 Q212 60 180 28 Z"/>'
    '</g>'
    '<text x="56" y="122" fill="#38bdf8" font-family="Inter, Arial, sans-serif" font-size="15" font-weight="700" letter-spacing="3">AURORA OPERATIONS SUITE</text>'
    '<text x="56" y="178" fill="#ffffff" font-family="Inter, Arial, sans-serif" font-size="44" font-weight="800">Airline Support &amp; Feedback Triage</text>'
    '<text x="56" y="222" fill="#cbd5e1" font-family="Inter, Arial, sans-serif" font-size="19">Instant mood detection, priority SLA routing, and staff-ready replies.</text>'
    '</svg>'
)

if banner_path is not None:
    b64 = base64.b64encode(banner_path.read_bytes()).decode("ascii")
    banner_html = (
        f'<img src="data:image/png;base64,{b64}" '
        f'style="width:100%;max-height:320px;object-fit:cover;border-radius:20px;'
        f'border:1px solid rgba(56,189,248,0.35);box-shadow:0 20px 50px rgba(0,0,0,0.55);" />'
    )
else:
    banner_html = SVG_BANNER

st.markdown(
    "<style>"
    ".landing-wrap{max-width:1020px;margin:1.2rem auto 0 auto;}"
    ".landing-card{background:linear-gradient(135deg,rgba(30,41,59,0.88),rgba(15,23,42,0.96));"
    "border:1px solid rgba(56,189,248,0.28);border-radius:20px;padding:1.75rem 2rem;margin-top:1.15rem;}"
    ".landing-sub{color:#cbd5e1;font-size:1.04rem;line-height:1.65;margin:0 0 1.35rem 0;}"
    ".mini-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;}"
    ".mini-tile{background:rgba(15,23,42,0.82);border:1px solid rgba(148,163,184,0.22);border-radius:14px;padding:14px 16px;}"
    ".mini-tile strong{display:block;color:#38bdf8;font-size:0.95rem;margin-bottom:4px;}"
    ".mini-tile span{color:#e2e8f0;font-size:0.88rem;}"
    "</style>"
    f'<div class="landing-wrap">{banner_html}'
    '<div class="landing-card">'
    '<p class="landing-sub">Reads passenger feedback, flags urgent disruptions and low-confidence tickets for staff, '
    'and drafts clear replies. Use the sidebar to open Live Triage or Benchmarks.</p>'
    '<div class="mini-grid">'
    '<div class="mini-tile"><strong>💬 Live Triage</strong><span>Single-message check &amp; CSV/TXT/PDF batch scoring.</span></div>'
    '<div class="mini-tile"><strong>📊 Benchmarks</strong><span>8 evaluation charts &amp; live issue summaries.</span></div>'
    '<div class="mini-tile"><strong>⚡ Fast Replies</strong><span>Context-aware drafts ready for support agents.</span></div>'
    '</div></div></div>',
    unsafe_allow_html=True,
)