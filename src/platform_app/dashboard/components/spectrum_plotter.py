from __future__ import annotations

import math

import plotly.graph_objects as go

from core_engine.domain.models.spectrum import MSSpectrum, Peak

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"
BASE_PEAK_MAGENTA = "#ff007f"
PLOT_BG = "#0a0e17"
GRID_COLOR = "rgba(255, 255, 255, 0.05)"
AXIS_LINE_COLOR = "rgba(255, 255, 255, 0.15)"

STEM_LINE_WIDTH = 1.2
MARKER_SIZE = 3
BASE_MARKER_SIZE = 4
TOP_ANNOTATION_COUNT = 3
ANNOTATION_Y_SHIFT = 15

Y_RANGE = (0.0, 1.15)

_INTENSITY_SCALES = ("linear", "sqrt")
_SCALE_TITLES = {
    "linear": "Relative Intensity (1.0 = base peak)",
    "sqrt": "Square Root of Relative Intensity",
}
_SCALE_ALIASES = {
    "linear": "linear",
    "sqrt": "sqrt",
    "square root": "sqrt",
    "square root (√i)": "sqrt",
    "√i": "sqrt",
}


class InvalidScaleError(ValueError):
    """Raised when an unsupported intensity scale is requested."""


def _normalize_intensity_scale(intensity_scale: str) -> str:
    key = intensity_scale.strip().lower()
    return _SCALE_ALIASES.get(key, key)


def _relative_intensity(peak: Peak, base_peak: Peak) -> float:
    if base_peak.intensity <= 0:
        return 0.0
    return peak.intensity / base_peak.intensity


def _relative_intensity_percent(peak: Peak, base_peak: Peak) -> float:
    return _relative_intensity(peak, base_peak) * 100.0


def _display_intensity(relative: float, scale: str) -> float:
    return math.sqrt(relative) if scale == "sqrt" else relative


def _stem_arrays(
    peaks: list[Peak], base_peak: Peak, scale: str
) -> tuple[list[float | None], list[float | None]]:
    x_values: list[float | None] = []
    y_values: list[float | None] = []
    for peak in peaks:
        x_values.extend([peak.mz, peak.mz, None])
        y_values.extend(
            [0.0, _display_intensity(_relative_intensity(peak, base_peak), scale), None]
        )
    return x_values, y_values


def _hover_template(precursor_available: bool) -> str:
    template = (
        "<b>m/z</b> %{customdata[0]:.4f}<br>" "<b>Relative Intensity</b> %{customdata[1]:.1f}%"
    )
    if precursor_available:
        template += "<br><b>Precursor m/z</b> %{customdata[2]:.4f}"
    return template + "<extra></extra>"


def _peak_marker_trace(
    peaks: list[Peak],
    base_peak: Peak,
    scale: str,
    color: str,
    customdata: list[list[float]],
    hover_template: str,
    marker_size: int,
) -> go.Scatter:
    return go.Scatter(
        x=[peak.mz for peak in peaks],
        y=[_display_intensity(_relative_intensity(peak, base_peak), scale) for peak in peaks],
        mode="markers",
        marker={"color": color, "size": marker_size, "symbol": "circle", "line": {"width": 0}},
        customdata=customdata,
        hovertemplate=hover_template,
        showlegend=False,
    )


def _top_peaks(peaks: list[Peak]) -> list[Peak]:
    return sorted(peaks, key=lambda peak: peak.intensity, reverse=True)[:TOP_ANNOTATION_COUNT]


def build_spectrum_figure(
    spectrum: MSSpectrum,
    title: str | None = None,
    *,
    intensity_scale: str = "Linear",
    cutoff_pct: float = 0.0,
) -> go.Figure:
    """Render a clean dark MS/MS spectrum with non-crossing peak labels.

    Rendering-only options never mutate the source spectrum:

    - ``intensity_scale``: ``"Linear"`` / ``"Square Root (√I)"`` (aliases and
      casing accepted). Intensities are always shown relative to the base peak.
    - ``cutoff_pct``: peaks below this percentage of the base peak are hidden
      visually; the full peak list stays available on the ``spectrum`` object.
    """
    scale = _normalize_intensity_scale(intensity_scale)
    if scale not in _INTENSITY_SCALES:
        raise InvalidScaleError(f"Intensity scale must be one of {_INTENSITY_SCALES}.")
    cutoff = min(max(cutoff_pct, 0.0), 100.0)

    base_peak = spectrum.base_peak
    visible = [
        peak for peak in spectrum.peaks if _relative_intensity_percent(peak, base_peak) >= cutoff
    ]
    fragment_peaks = [peak for peak in visible if peak is not base_peak]

    precursor = spectrum.precursor_mz
    precursor_available = isinstance(precursor, (int, float)) and precursor > 0
    hover_template = _hover_template(precursor_available)

    def custom_rows(peaks: list[Peak]) -> list[list[float | None]]:
        rows: list[list[float | None]] = []
        for peak in peaks:
            rows.append(
                [
                    round(peak.mz, 4),
                    round(_relative_intensity_percent(peak, base_peak), 1),
                    round(float(precursor), 4) if precursor_available else None,
                ]
            )
        return rows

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
                "gridcolor": GRID_COLOR,
                "showline": True,
                "linecolor": AXIS_LINE_COLOR,
                "zeroline": False,
                "color": "#eef2ff",
            },
            yaxis={
                "title": _SCALE_TITLES[scale],
                "range": list(Y_RANGE),
                "showgrid": True,
                "gridcolor": GRID_COLOR,
                "showline": True,
                "linecolor": AXIS_LINE_COLOR,
                "zeroline": False,
                "color": "#eef2ff",
            },
            margin={"l": 60, "r": 40, "t": 90, "b": 60},
        )
    )

    if fragment_peaks:
        fragment_x, fragment_y = _stem_arrays(fragment_peaks, base_peak, scale)
        figure.add_trace(
            go.Scatter(
                x=fragment_x,
                y=fragment_y,
                mode="lines",
                line={"color": NEON_CYAN, "width": STEM_LINE_WIDTH},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            _peak_marker_trace(
                fragment_peaks,
                base_peak,
                scale,
                NEON_CYAN,
                custom_rows(fragment_peaks),
                hover_template,
                MARKER_SIZE,
            )
        )

    base_x, base_y = _stem_arrays([base_peak], base_peak, scale)
    figure.add_trace(
        go.Scatter(
            x=base_x,
            y=base_y,
            mode="lines",
            line={"color": BASE_PEAK_MAGENTA, "width": STEM_LINE_WIDTH},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        _peak_marker_trace(
            [base_peak],
            base_peak,
            scale,
            BASE_PEAK_MAGENTA,
            custom_rows([base_peak]),
            hover_template,
            BASE_MARKER_SIZE,
        )
    )

    for peak in _top_peaks(visible):
        is_base = peak is base_peak
        label = f"{'Base Peak  ' if is_base else ''}{peak.mz:.3f} m/z"
        label += f" · {_relative_intensity_percent(peak, base_peak):.1f}%"
        figure.add_annotation(
            x=peak.mz,
            y=_display_intensity(_relative_intensity(peak, base_peak), scale),
            text=label,
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            yshift=ANNOTATION_Y_SHIFT,
            font={"color": BASE_PEAK_MAGENTA if is_base else NEON_CYAN, "size": 11},
            bgcolor="rgba(10, 14, 23, 0.85)",
            bordercolor="rgba(255, 0, 127, 0.5)" if is_base else "rgba(0, 243, 255, 0.4)",
            borderwidth=1,
            borderpad=3,
        )

    figure.add_annotation(
        x=spectrum.precursor_mz,
        y=-0.02,
        text=f"precursor {spectrum.precursor_mz:.4f}",
        showarrow=False,
        font={"color": NEON_PURPLE, "size": 11},
        xanchor="auto",
        yanchor="top",
    )
    return figure
