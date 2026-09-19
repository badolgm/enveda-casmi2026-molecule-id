from __future__ import annotations

import plotly.graph_objects as go

from core_engine.domain.models.spectrum import MSSpectrum

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"
PLOT_BG = "rgba(16, 24, 39, 0.7)"


def build_spectrum_figure(spectrum: MSSpectrum, title: str | None = None) -> go.Figure:
    """Render an interactive MS/MS spectrum as a dark neon stem plot.

    The base peak is annotated; hovering any stem reveals exact m/z and
    intensity. Compute from the raw spectrum is dependency-free.
    """
    base_peak = spectrum.base_peak
    x_stems: list[float | None] = []
    y_stems: list[float | None] = []
    for peak in spectrum.peaks:
        x_stems.extend([peak.mz, peak.mz, None])
        y_stems.extend([0.0, peak.intensity, None])

    figure = go.Figure(
        layout=go.Layout(
            title={
                "text": title or f"MS/MS Spectrum — {spectrum.spectrum_id}",
                "font": {"size": 18, "color": "#eef2ff"},
                "x": 0.5,
            },
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=PLOT_BG,
            font={"color": "#eef2ff", "family": "Inter, Segoe UI, sans-serif"},
            hovermode="closest",
            xaxis={
                "title": "m/z",
                "showgrid": True,
                "gridcolor": "rgba(157, 78, 221, 0.18)",
                "zeroline": False,
                "color": "#eef2ff",
            },
            yaxis={
                "title": "Intensity",
                "showgrid": True,
                "gridcolor": "rgba(0, 243, 255, 0.14)",
                "zeroline": False,
                "color": "#eef2ff",
            },
            margin={"l": 60, "r": 40, "t": 60, "b": 60},
        )
    )

    figure.add_trace(
        go.Scatter(
            x=x_stems,
            y=y_stems,
            mode="lines",
            line={"color": NEON_CYAN, "width": 1.6},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[peak.mz for peak in spectrum.peaks],
            y=[peak.intensity for peak in spectrum.peaks],
            mode="markers",
            marker={
                "color": NEON_PURPLE,
                "size": 7,
                "line": {"color": NEON_CYAN, "width": 1},
                "symbol": "diamond",
            },
            customdata=[[peak.mz, peak.intensity] for peak in spectrum.peaks],
            hovertemplate=(
                "<b>m/z</b> %{customdata[0]:.4f}<br>"
                "<b>intensity</b> %{customdata[1]:.1f}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    figure.add_annotation(
        x=base_peak.mz,
        y=base_peak.intensity,
        text=f"Base Peak  {base_peak.mz:.4f} m/z",
        showarrow=True,
        arrowhead=2,
        ax=-40,
        ay=-90,
        font={"color": NEON_CYAN, "size": 13},
        bordercolor="rgba(0, 243, 255, 0.5)",
        borderwidth=1,
        borderpad=6,
        bgcolor=PLOT_BG,
    )
    figure.add_annotation(
        x=spectrum.precursor_mz,
        y=0.0,
        text=f"precursor {spectrum.precursor_mz:.4f}",
        showarrow=False,
        font={"color": NEON_PURPLE, "size": 11},
        xanchor="auto",
        yshift=-18,
    )
    return figure
