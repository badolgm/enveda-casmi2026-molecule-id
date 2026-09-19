from __future__ import annotations

from core_engine.domain.models.candidate import CandidateMolecule

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"

_TABLE_CSS = f"""
<style>
.prediction-table {{
  width: 100%;
  border-collapse: collapse;
  background: rgba(16, 24, 39, 0.7);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(157, 78, 221, 0.35);
  border-radius: 14px;
  overflow: hidden;
  font-size: 0.86rem;
}}
.prediction-table th {{
  text-align: left;
  padding: 0.7rem 0.9rem;
  color: {NEON_CYAN};
  letter-spacing: 0.1em;
  text-transform: uppercase;
  font-size: 0.7rem;
  border-bottom: 1px solid rgba(157, 78, 221, 0.35);
}}
.prediction-table td {{
  padding: 0.6rem 0.9rem;
  border-bottom: 1px solid rgba(238, 242, 255, 0.06);
}}
.prediction-table .rank {{
  color: {NEON_PURPLE};
  font-weight: 700;
}}
.prediction-table .smiles {{
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
  color: #eef2ff;
  word-break: break-all;
}}
.prediction-table .pill {{
  display: inline-block;
  padding: 0.15rem 0.6rem;
  border-radius: 999px;
  border: 1px solid rgba(0, 243, 255, 0.4);
  color: {NEON_CYAN};
  font-size: 0.75rem;
}}
.score-bar {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
}}
.score-track {{
  flex: 1;
  height: 8px;
  border-radius: 999px;
  background: rgba(238, 242, 255, 0.08);
  overflow: hidden;
}}
.score-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  box-shadow: 0 0 10px rgba(0, 243, 255, 0.5);
}}
</style>
"""


def render_candidates_html(candidates: list[CandidateMolecule]) -> str:
    """Render the Top-N prediction table as an HTML glassmorphic widget."""
    rows = []
    for rank, candidate in enumerate(candidates, start=1):
        name_display = candidate.name or "—"
        rows.append(
            (
                f"<tr>"
                f'<td class="rank">#{rank:02d}</td>'
                f'<td class="smiles">{candidate.canonical_smiles}</td>'
                f'<td><span class="pill">{candidate.formula}</span></td>'
                f"<td>{candidate.exact_mass:.5f}</td>"
                f"<td>{name_display}</td>"
                f'<td><div class="score-bar">'
                f'<div class="score-track"><div class="score-fill" '
                f'style="width: {min(candidate.score * 100, 100):.1f}%"></div></div>'
                f"<span>{candidate.score:.4f}</span>"
                f"</div></td>"
                f"</tr>"
            )
        )
    body = "\n".join(rows)
    return (
        _TABLE_CSS
        + '<div class="glass-card">'
        + "<table class='prediction-table'>"
        + "<thead><tr>"
        + "<th>Rank</th><th>SMILES</th><th>Formula</th><th>Exact Mass</th>"
        + "<th>Name</th><th>Score</th>"
        + "</tr></thead>"
        + f"<tbody>{body}</tbody>"
        + "</table></div>"
    )


def empty_candidates_html() -> str:
    """Render an empty state for the prediction table."""
    return (
        '<div class="glass-card" style="text-align:center;padding:2rem;">'
        "No predictions yet — select a spectrum and run inference."
        "</div>"
    )
