from __future__ import annotations

import streamlit as st

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"
GLASS_BG = "rgba(16, 24, 39, 0.7)"
PAGE_BG = "#0b1020"

GLASS_CSS = f"""
<style>
:root {{
  --neon-cyan: {NEON_CYAN};
  --neon-purple: {NEON_PURPLE};
}}

.stApp {{
  background: radial-gradient(1200px 600px at 10% -10%, rgba(157, 78, 221, 0.25), transparent 60%),
             radial-gradient(1000px 500px at 110% 0%, rgba(0, 243, 255, 0.18), transparent 55%),
             {PAGE_BG};
  color: #eef2ff;
  font-family: "Inter", "Segoe UI", sans-serif;
}}

[data-testid="stHeader"] {{
  background: transparent;
}}

.glass-card {{
  background: {GLASS_BG};
  backdrop-filter: blur(14px) saturate(140%);
  -webkit-backdrop-filter: blur(14px) saturate(140%);
  border: 1px solid rgba(157, 78, 221, 0.35);
  border-radius: 18px;
  padding: 1.1rem 1.3rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 0 18px rgba(0, 243, 255, 0.10), 0 8px 40px rgba(0, 0, 0, 0.45);
}}

.metric-row {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 0.9rem;
  margin-bottom: 0.2rem;
}}

.metric-card {{
  background: {GLASS_BG};
  backdrop-filter: blur(14px);
  border: 1px solid rgba(0, 243, 255, 0.30);
  border-radius: 16px;
  padding: 0.85rem 1rem;
  text-align: center;
  box-shadow: 0 0 14px rgba(0, 243, 255, 0.08);
}}

.metric-label {{
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: rgba(238, 242, 255, 0.65);
}}

.metric-value {{
  font-size: 1.5rem;
  font-weight: 700;
  margin-top: 0.15rem;
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}}

.neon-title {{
  font-size: 2.2rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin-bottom: 0.2rem;
}}

.neon-gradient-text {{
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}}

.telemetry-subtitle {{
  color: rgba(238, 242, 255, 0.6);
  font-size: 0.95rem;
  margin-bottom: 1rem;
}}

.stButton > button {{
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  color: #0b1020;
  font-weight: 700;
  border: none;
  border-radius: 12px;
  padding: 0.6rem 1.4rem;
  box-shadow: 0 0 18px rgba(0, 243, 255, 0.35);
  transition: transform 0.12s ease, box-shadow 0.12s ease;
}}

.stButton > button:hover {{
  transform: translateY(-2px);
  box-shadow: 0 0 26px rgba(0, 243, 255, 0.55);
}}

[data-testid="stVerticalBlock"] {{
  gap: 0.3rem;
}}

.block-container {{
  padding-top: 2.2rem;
  max-width: 1180px;
}}
</style>
"""


def apply_styles() -> None:
    """Inject the glassmorphic dark design system into the active Streamlit page."""
    st.markdown(GLASS_CSS, unsafe_allow_html=True)
