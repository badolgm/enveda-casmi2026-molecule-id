from __future__ import annotations

import streamlit as st

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"
BASE_PEAK_MAGENTA = "#ff007f"
LABEL_COLOR = "#94a3b8"
GLASS_BG = "rgba(16, 24, 39, 0.75)"
GLASS_BLUR = "12px"
GLASS_BORDER = "1px solid rgba(0, 243, 255, 0.25)"
PAGE_BG = "#060911"

GLASS_CSS = f"""
<style>
:root {{
  --neon-cyan: {NEON_CYAN};
  --neon-purple: {NEON_PURPLE};
  --base-magenta: {BASE_PEAK_MAGENTA};
  --label-slate: {LABEL_COLOR};
}}

.stApp {{
  background: radial-gradient(1400px 700px at 0% -10%, rgba(157, 78, 221, 0.22), transparent 60%),
             radial-gradient(1200px 600px at 110% 0%, rgba(0, 243, 255, 0.16), transparent 55%),
             {PAGE_BG};
  color: #eef2ff;
  font-family: "Inter", "Segoe UI", sans-serif;
}}

[data-testid="stHeader"] {{
  background: transparent;
}}

.block-container {{
  padding-top: 1.4rem;
  max-width: 1400px;
}}

/* ---------- Header & telemetry bar ---------- */
.lab-header {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1.2rem;
  flex-wrap: wrap;
  margin-bottom: 1.2rem;
}}

.neon-title {{
  font-size: 2.1rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin: 0;
  color: #eef2ff;
}}

.neon-gradient-text {{
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}}

.telemetry-bar {{
  display: flex;
  justify-content: flex-end;
  gap: 0.75rem;
  flex-wrap: wrap;
}}

.telemetry-card {{
  background: {GLASS_BG};
  backdrop-filter: blur({GLASS_BLUR}) saturate(140%);
  -webkit-backdrop-filter: blur({GLASS_BLUR}) saturate(140%);
  border: {GLASS_BORDER};
  border-radius: 14px;
  padding: 0.6rem 1rem;
  min-width: 150px;
  text-align: left;
  box-shadow: 0 0 16px rgba(0, 243, 255, 0.12);
}}

.telemetry-label {{
  font-size: 0.66rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: {LABEL_COLOR};
}}

.telemetry-value {{
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
  font-size: 1.05rem;
  font-weight: 700;
  color: {NEON_CYAN};
  text-shadow: 0 0 12px rgba(0, 243, 255, 0.65);
  margin-top: 0.12rem;
}}

/* ---------- Cards ---------- */
.glass-card {{
  background: {GLASS_BG};
  backdrop-filter: blur({GLASS_BLUR}) saturate(140%);
  -webkit-backdrop-filter: blur({GLASS_BLUR}) saturate(140%);
  border: {GLASS_BORDER};
  border-radius: 18px;
  padding: 1.1rem 1.3rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 0 18px rgba(0, 243, 255, 0.10), 0 8px 40px rgba(0, 0, 0, 0.45);
}}

.section-title {{
  color: {NEON_CYAN};
  font-weight: 700;
  letter-spacing: 0.04em;
  margin-bottom: 0.6rem;
}}

/* ---------- Metric row ---------- */
.metric-row {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.9rem;
  margin-bottom: 0.2rem;
  align-items: stretch;
}}

.metric-card {{
  min-width: 0;
  overflow-wrap: anywhere;
  background: {GLASS_BG};
  backdrop-filter: blur({GLASS_BLUR});
  border: {GLASS_BORDER};
  border-radius: 16px;
  padding: 0.85rem 1rem;
  text-align: center;
  box-shadow: 0 0 14px rgba(0, 243, 255, 0.08);
}}

.metric-label {{
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: {LABEL_COLOR};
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

/* ---------- Structure renderer ---------- */
.molecule-title {{
  display: block;
  margin: 0 0 1rem 0;
  padding: 0.6rem 0.9rem;
  background: rgba(15, 23, 42, 0.55);
  border: 1px solid rgba(0, 243, 255, 0.18);
  border-radius: 10px;
  color: {LABEL_COLOR};
  font-size: 0.88rem;
  line-height: 1.6;
  word-wrap: break-word;
  overflow-wrap: anywhere;
}}

.structure-frame {{
  margin-top: 0.8rem;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(0, 243, 255, 0.3);
  border-radius: 12px;
  padding: 1rem;
  display: flex;
  justify-content: center;
  align-items: center;
  min-width: 0;
  max-width: 100%;
  overflow: hidden;
  box-shadow: inset 0 0 26px rgba(0, 243, 255, 0.08), 0 0 22px rgba(157, 78, 221, 0.16);
}}

.structure-frame [data-testid="stImage"] {{
  background: transparent;
}}

.structure-frame img {{
  background: transparent;
  border-radius: 10px;
  max-width: 100%;
  height: auto;
}}

.badge {{
  display: inline-block;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  border: 1px solid rgba(0, 243, 255, 0.4);
  background: rgba(15, 23, 42, 0.9);
  color: #00f3ff;
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-top: 0.75rem;
  line-height: 1.5;
  pointer-events: none;
  user-select: none;
}}

.telemetry-subtitle {{
  color: {LABEL_COLOR};
  font-size: 0.95rem;
  margin-bottom: 1rem;
}}

/* ---------- Controls & buttons ---------- */
.stButton > button {{
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  color: #060911;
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
</style>
"""


def apply_styles() -> None:
    """Inject the glassmorphic dark design system into the active Streamlit page."""
    st.markdown(GLASS_CSS, unsafe_allow_html=True)


def render_header(peak_count: int | None = None) -> None:
    """Render the full-width lab header with the glowing telemetry bar.

    ``peak_count`` feeds the ``PEAKS DETECTED`` telemetry card dynamically
    from the currently active spectrum (falls back to an em dash when None).
    """
    peaks = "--" if peak_count is None else str(peak_count)
    st.markdown(
        '<div class="lab-header">'
        '<h1 class="neon-title">⚛ ENVEDA <span class="neon-gradient-text">CASMI 2026</span>'
        " — MOLECULAR DISCOVERY LAB</h1>"
        '<div class="telemetry-bar">'
        '<div class="telemetry-card"><div class="telemetry-label">Analysis Time</div>'
        '<div class="telemetry-value">01:35min</div></div>'
        '<div class="telemetry-card"><div class="telemetry-label">System Load</div>'
        '<div class="telemetry-value">0.0%</div></div>'
        '<div class="telemetry-card"><div class="telemetry-label">Peaks Detected</div>'
        f'<div class="telemetry-value">{peaks}</div></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
