from __future__ import annotations

from core_engine.domain.models.candidate import CandidateMolecule

NEON_CYAN = "#00f3ff"
NEON_PURPLE = "#9d4edd"
GLASS_BG = "rgba(16, 24, 39, 0.75)"
GLASS_BORDER = "1px solid rgba(0, 243, 255, 0.25)"
LABEL_COLOR = "#94a3b8"

_TABLE_CSS = f"""
<style>
.prediction-table {{
  width: 100%;
  border-collapse: collapse;
  background: {GLASS_BG};
  backdrop-filter: blur(12px);
  border: {GLASS_BORDER};
  border-radius: 16px;
  overflow: hidden;
  font-size: 0.86rem;
  box-shadow: 0 0 18px rgba(0, 243, 255, 0.10);
}}
.prediction-table th {{
  text-align: left;
  padding: 0.7rem 0.9rem;
  color: {NEON_CYAN};
  letter-spacing: 0.1em;
  text-transform: uppercase;
  font-size: 0.7rem;
  border-bottom: 1px solid rgba(0, 243, 255, 0.3);
  text-shadow: 0 0 10px rgba(0, 243, 255, 0.45);
}}
.prediction-table td {{
  padding: 0.6rem 0.9rem;
  border-bottom: 1px solid rgba(238, 242, 255, 0.06);
}}
.prediction-table tr:hover td {{
  background: rgba(0, 243, 255, 0.05);
}}
.prediction-table .rank {{
  color: {NEON_CYAN};
  font-weight: 700;
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
}}
.prediction-table .smiles {{
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
  color: #eef2ff;
  word-break: break-all;
}}
.prediction-table .formula {{
  display: inline-block;
  padding: 0.15rem 0.6rem;
  border-radius: 999px;
  border: 1px solid rgba(0, 243, 255, 0.4);
  color: {NEON_CYAN};
  font-size: 0.75rem;
}}
.prediction-table .mass {{
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
  color: {LABEL_COLOR};
}}
.score-bar {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
}}
.score-track {{
  flex: 1;
  height: 9px;
  border-radius: 999px;
  background: rgba(238, 242, 255, 0.08);
  overflow: hidden;
}}
.score-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PURPLE});
  box-shadow: 0 0 12px rgba(0, 243, 255, 0.55);
}}
.score-value {{
  font-family: "JetBrains Mono", "Cascadia Code", monospace;
  color: {NEON_CYAN};
  min-width: 3.2em;
  text-align: right;
}}
</style>
"""


def render_candidates_html(candidates: list[CandidateMolecule]) -> str:
    """Render the Top-25 prediction table as a glassmorphic HTML widget.

    Columns: Rank, SMILES String, Confidence Score (gradient progress bar),
    Formula, Exact Mass.
    """
    rows = []
    for rank, candidate in enumerate(candidates, start=1):
        score_pct = min(candidate.score * 100, 100.0)
        rows.append(
            (
                f"<tr>"
                f'<td class="rank">#{rank:02d}</td>'
                f'<td class="smiles">{candidate.canonical_smiles}</td>'
                f'<td><div class="score-bar">'
                f'<div class="score-track"><div class="score-fill" '
                f'style="width: {score_pct:.1f}%"></div></div>'
                f'<span class="score-value">{candidate.score:.3f}</span>'
                f"</div></td>"
                f'<td><span class="formula">{candidate.formula}</span></td>'
                f"<td>{candidate.exact_mass:.5f}</td>"
                f"</tr>"
            )
        )
    body = "\n".join(rows)
    return (
        _TABLE_CSS
        + '<div class="glass-card">'
        + "<table class='prediction-table'>"
        + "<thead><tr>"
        + "<th>Rank</th><th>SMILES String</th><th>Confidence Score</th>"
        + "<th>Formula</th><th>Exact Mass</th>"
        + "</tr></thead>"
        + f"<tbody>{body}</tbody>"
        + "</table></div>"
    )


def empty_candidates_html() -> str:
    """Render an empty state for the prediction table."""
    return (
        '<div class="glass-card" style="text-align:center;padding:2rem;color:'
        f'{LABEL_COLOR};">'
        "No predictions yet — select a spectrum and run inference."
        "</div>"
    )
