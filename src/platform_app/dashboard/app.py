from __future__ import annotations

import streamlit as st

from core_engine.application.use_cases.predict_molecule import PredictMoleculeRequest
from core_engine.domain.models.spectrum import MSSpectrum
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RdkitUnavailableError
from core_engine.infrastructure.data_sources.parquet_spectrum_repository import (
    DatasetNotFoundError,
    ParquetSpectrumRepository,
)
from platform_app.api.service_container import get_container
from platform_app.dashboard.components.candidate_table import (
    empty_candidates_html,
    render_candidates_html,
)
from platform_app.dashboard.components.spectrum_plotter import build_spectrum_figure
from platform_app.dashboard.components.styles import apply_styles, render_header

DATASET_SAMPLE = "Sample Synthetic Data"
DATASET_TRAIN = "Real Train Set (train.parquet)"
DATASET_TEST = "Real Test Set (test.parquet)"
TRAIN_SEARCH_LIMIT = 50

st.set_page_config(
    page_title="Enveda CASMI 2026 — Molecule ID Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

container = get_container()


@st.cache_resource(show_spinner=False)
def _dataset_repository(source: str) -> ParquetSpectrumRepository | None:
    """Build (and cache) the repository backing a dataset selector option."""
    if source == DATASET_SAMPLE:
        return None
    path = (
        container.settings.data.train_parquet
        if source == DATASET_TRAIN
        else container.settings.data.test_parquet
    )
    try:
        return ParquetSpectrumRepository(path)
    except DatasetNotFoundError:
        return None


def _format_energy(metadata: dict) -> str:
    values = metadata.get("collision_energy_ev")
    if values is None:
        return "—"
    units = metadata.get("collision_energy_orig_units") or "eV"
    rendered = ", ".join(f"{value:g}" for value in values)
    rendered += f" {units}".rstrip()
    return rendered


def _match_label(match: dict) -> str:
    smiles = str(match.get("normalized_smiles") or "—")[:44]
    return f"{match.get('inchikey')} · {smiles} · {match.get('molecular_formula')}"


def _spectrum_label(spectrum: MSSpectrum) -> str:
    metadata = spectrum.metadata
    energy = _format_energy(metadata)
    return (
        f"{spectrum.spectrum_id} · {spectrum.adduct.name} · "
        f"{spectrum.precursor_mz:.4f} m/z · {energy}"
    )


def _resolve_active_spectrum(dataset: str) -> MSSpectrum | None:
    if dataset == DATASET_SAMPLE:
        spectra = container.spectrum_repository.list_all()
        spectrum_ids = [spectrum.spectrum_id for spectrum in spectra]
        selected_id = st.selectbox("Spectrum", spectrum_ids, key="sample_spectrum")
        return container.spectrum_repository.get_by_id(selected_id)

    repository = _dataset_repository(dataset)
    if repository is None:
        st.sidebar.error(
            "Raw dataset directory not found. Download and unzip the competition "
            "data into `data/raw/enveda-CASMI26-molecule-id-mass-spectra/`."
        )
        return None

    if dataset == DATASET_TRAIN:
        query = st.sidebar.text_input(
            "Search molecule (InChIKey or SMILES)",
            placeholder="e.g. AAALVYBICLMAMA or c1ccccc1...",
        )
        matches = repository.search_molecules(query, limit=TRAIN_SEARCH_LIMIT)
        if not matches:
            st.sidebar.info("No molecule matched the search query.")
            return None
        selected_match = st.sidebar.selectbox(
            "Molecule match",
            [_match_label(match) for match in matches],
            key="train_match",
        )
        molecule_id = selected_match.split(" · ")[0]
    else:
        molecule_ids = repository.list_molecule_ids()
        if not molecule_ids:
            st.sidebar.info("The dataset contains no molecule identifiers.")
            return None
        molecule_id = st.sidebar.selectbox(
            "Molecule (molecule_id)",
            molecule_ids,
            key="test_molecule",
            index=None,
            placeholder="Type to search molecule_id...",
        )
        if molecule_id is None:
            return None

    spectra = repository.get_spectra_by_molecule(molecule_id)
    if not spectra:
        st.sidebar.info(f"No spectra stored for molecule '{molecule_id}'.")
        return None
    if len(spectra) == 1:
        return spectra[0]
    selected_id = st.sidebar.selectbox(
        "Spectrum (spectrum_id)",
        [_spectrum_label(spectrum) for spectrum in spectra],
        key=f"{dataset}_spectrum",
    )
    return spectra[
        next(
            index
            for index, spectrum in enumerate(spectra)
            if _spectrum_label(spectrum) == selected_id
        )
    ]


def _render_metrics(spectrum: MSSpectrum, strategy: str | None, latency: float | None) -> None:
    metadata = spectrum.metadata
    ionization = str(metadata.get("ionization_mode") or "—")
    st.markdown(
        '<div class="metric-row">'
        f'<div class="metric-card"><div class="metric-label">Precursor m/z</div>'
        f'<div class="metric-value">{spectrum.precursor_mz:.4f}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Adduct</div>'
        f'<div class="metric-value">{spectrum.adduct.name}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Ionization Mode</div>'
        f'<div class="metric-value">{ionization}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Collision Energy</div>'
        f'<div class="metric-value">{_format_energy(metadata)}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Engine</div>'
        f'<div class="metric-value">{strategy or "idle"}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Latency</div>'
        f'<div class="metric-value">{latency if latency is not None else "—"} ms</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_structure_block(spectrum: MSSpectrum) -> None:
    st.markdown(
        '##### <span class="section-title">Molecular Structure</span>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    smiles = spectrum.metadata.get("normalized_smiles")
    if not smiles:
        st.info("No structural data (normalized_smiles) is stored for this dataset/molecule.")
    else:
        formula = spectrum.metadata.get("molecular_formula")
        inchikey = spectrum.metadata.get("inchikey")
        st.markdown(
            '<div class="molecule-title">'
            f"<b>Selected molecule</b> · {formula} · {inchikey}"
            "</div>",
            unsafe_allow_html=True,
        )
        try:
            png = container.rdkit.draw_png(smiles)
            st.markdown('<div class="structure-frame">', unsafe_allow_html=True)
            st.image(png, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown(
                '<span class="badge">2D Render · Rotation Locked (3D WIP)</span>',
                unsafe_allow_html=True,
            )
        except (RdkitUnavailableError, ValueError) as error:
            st.warning(f"Structure renderer unavailable: {error}")
    st.markdown("</div>", unsafe_allow_html=True)


def _render_spectrum_panel(spectrum: MSSpectrum) -> None:
    st.markdown(
        '##### <span class="section-title">MS/MS Spectrum Plotter</span>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    control_left, control_right = st.columns([1, 2])
    with control_left:
        scale_label = st.radio(
            "Intensity Scale",
            ["Linear", "Square Root (√I)"],
            key="intensity_scale_control",
        )
    with control_right:
        st.markdown("##### Visual Peak Cutoff")
        cutoff_pct = st.slider(
            "Visual Peak Cutoff %",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.1,
            key="peak_cutoff_control",
        )
    scale = "sqrt" if scale_label == "Square Root (√I)" else "linear"
    figure = build_spectrum_figure(
        spectrum,
        title=f"MS/MS Spectrum — {spectrum.spectrum_id}",
        intensity_scale=scale,
        cutoff_pct=cutoff_pct,
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
    st.caption(
        "Peak cutoff only hides low-intensity peaks from the view — the full raw "
        "peak list remains loaded and untouched."
    )
    st.markdown("</div>", unsafe_allow_html=True)
    with st.expander("Spectrum metadata", expanded=False):
        st.json(spectrum.metadata)


def _run_inference(spectrum: MSSpectrum) -> None:
    request = PredictMoleculeRequest(
        spectrum_id=spectrum.spectrum_id,
        inline_spectrum=spectrum,
        strategy="spectral-matching",
        top_k=25,
    )
    result = container.predict_use_case.execute(request)
    st.session_state["prediction"] = {
        "result": result,
        "spectrum_id": spectrum.spectrum_id,
    }


def _invalidate_stale_prediction(spectrum: MSSpectrum | None) -> None:
    """Drop cached candidate results as soon as the active spectrum changes."""
    prediction = st.session_state.get("prediction")
    if prediction and (spectrum is None or prediction.get("spectrum_id") != spectrum.spectrum_id):
        st.session_state.pop("prediction", None)


with st.sidebar:
    st.markdown("#### Dataset source")
    dataset = st.radio(
        "Dataset",
        [DATASET_SAMPLE, DATASET_TRAIN, DATASET_TEST],
        label_visibility="collapsed",
    )

active_spectrum = _resolve_active_spectrum(dataset)

_invalidate_stale_prediction(active_spectrum)

if active_spectrum is None:
    st.info("Select a dataset and a molecule to start exploring spectra.")
    st.stop()

render_header(peak_count=len(active_spectrum.peaks))

top_left, top_right = st.columns([1, 1], gap="medium")

with top_left:
    _render_spectrum_panel(active_spectrum)

with top_right:
    _render_structure_block(active_spectrum)
    if st.button(
        "Run Inference · Top-25 Candidates",
        type="primary",
        key="run_inference_button",
    ):
        _run_inference(active_spectrum)

prediction = st.session_state.get("prediction")
candidates = prediction["result"].candidates if prediction else []
latency = prediction["result"].latency_ms if prediction else None
strategy = prediction["result"].strategy if prediction else None

_render_metrics(active_spectrum, strategy, latency)

st.markdown(
    '##### <span class="section-title">Top-25 SMILES Candidate Predictions</span>',
    unsafe_allow_html=True,
)
if candidates:
    st.markdown(render_candidates_html(candidates), unsafe_allow_html=True)
else:
    st.markdown(empty_candidates_html(), unsafe_allow_html=True)
