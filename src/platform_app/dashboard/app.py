from __future__ import annotations

import streamlit as st

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RdkitUnavailableError
from platform_app.api.service_container import get_container
from platform_app.dashboard.components.candidate_table import (
    empty_candidates_html,
    render_candidates_html,
)
from platform_app.dashboard.components.spectrum_plotter import build_spectrum_figure
from platform_app.dashboard.components.styles import apply_styles

st.set_page_config(
    page_title="Enveda CASMI 2026 — Molecule ID Console",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_styles()

container = get_container()
spectra = container.spectrum_repository.list_all()
spectrum_ids = [spectrum.spectrum_id for spectrum in spectra]

st.markdown(
    '<h1 class="neon-title">Enveda <span class="neon-gradient-text">CASMI 2026</span> — '
    "Molecule ID Console</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="telemetry-subtitle">MS/MS spectral inference &amp; candidate triage · '
    "dark glassmorphic telemetry console</div>",
    unsafe_allow_html=True,
)

selected_id = st.selectbox("Spectrum", spectrum_ids, label_visibility="collapsed")
spectrum = container.spectrum_repository.get_by_id(selected_id)

if st.button("Run Inference", type="primary"):
    result = container.predict_use_case.execute(
        container.predict_use_case.build_request(selected_id, top_k=25)
    )
    st.session_state["prediction"] = {
        "result": result,
        "spectrum_id": selected_id,
    }

prediction = st.session_state.get("prediction")
if prediction and prediction["spectrum_id"] != selected_id:
    prediction = None

candidates = prediction["result"].candidates if prediction else []
latency = prediction["result"].latency_ms if prediction else None
strategy = prediction["result"].strategy if prediction else None

st.markdown(
    '<div class="metric-row">'
    f'<div class="metric-card"><div class="metric-label">Precursor m/z</div>'
    f'<div class="metric-value">{spectrum.precursor_mz:.4f}</div></div>'
    f'<div class="metric-card"><div class="metric-label">Adduct</div>'
    f'<div class="metric-value">{spectrum.adduct.name}</div></div>'
    f'<div class="metric-card"><div class="metric-label">Neutral Mass</div>'
    f'<div class="metric-value">{spectrum.precursor_neutral_mass:.4f}</div></div>'
    f'<div class="metric-card"><div class="metric-label">Engine</div>'
    f'<div class="metric-value">{strategy or "idle"}</div></div>'
    f'<div class="metric-card"><div class="metric-label">Latency</div>'
    f'<div class="metric-value">{latency if latency is not None else "—"} ms</div></div>'
    "</div>",
    unsafe_allow_html=True,
)

tab_spectrum, tab_structure, tab_predictions = st.tabs(
    ["MS/MS Spectrum", "Candidate Structure", "Top-25 Predictions"]
)

with tab_spectrum:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    figure = build_spectrum_figure(spectrum, title=f"MS/MS Spectrum — {spectrum.spectrum_id}")
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
    st.markdown("</div>", unsafe_allow_html=True)

with tab_structure:
    if candidates:
        smiles_options = [
            f"#{rank:<3} {candidate.canonical_smiles}  ({candidate.name or 'unknown'})"
            for rank, candidate in enumerate(candidates, start=1)
        ]
        selection = st.selectbox("Top candidate", smiles_options, label_visibility="collapsed")
        rank = int(selection.split(" ")[0].lstrip("#")) - 1
        candidate = candidates[rank]
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(
            f"**{candidate.name or rank}**  ·  {candidate.formula}  ·  "
            f"{candidate.exact_mass:.5f} Da"
        )
        try:
            png = container.rdkit.draw_png(candidate.canonical_smiles)
            st.image(png, width=420)
        except (RdkitUnavailableError, ValueError) as error:
            st.warning(f"Structure renderer unavailable: {error}")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(empty_candidates_html(), unsafe_allow_html=True)

with tab_predictions:
    if candidates:
        st.markdown(render_candidates_html(candidates), unsafe_allow_html=True)
    else:
        st.markdown(empty_candidates_html(), unsafe_allow_html=True)
