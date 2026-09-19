from __future__ import annotations

from pathlib import Path

import polars as pl

from core_engine.application.ports.model import SubmissionExporterPort


class ParquetSubmissionExporter(SubmissionExporterPort):
    """Persists a ranked prediction table to a Parquet artifact."""

    def export(self, rows: list[dict], output_path: str) -> None:
        frame = pl.DataFrame(rows)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
