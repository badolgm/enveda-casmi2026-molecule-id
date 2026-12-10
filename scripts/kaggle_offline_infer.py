"""Kaggle-offline / local inference for Enveda CASMI 2026.

Runs 100% offline (no network, no pip installs). Auto-detects Kaggle input
paths and falls back to local repo paths. Writes a Kaggle-compliant
`molecule_id,smiles` submission CSV and performs strict validation.

Usage (local smoke):
  python scripts/kaggle_offline_infer.py --limit 5 --output /tmp/submission_smoke.csv

Usage (Kaggle):
  python /kaggle/input/<code-dataset>/scripts/kaggle_offline_infer.py
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Sequence

# ---------------------------------------------------------------------------
# Path bootstrap (NO config/ on sys.path to avoid stdlib logging shadowing)
# ---------------------------------------------------------------------------


def _has_code(root: Path) -> bool:
    return (root / "src").is_dir() and (root / "config").is_dir()


def _find_repo_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if _has_code(parent):
            return parent
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates: list[Path] = []
        candidates.extend(sorted(kaggle_input.glob("*")))
        candidates.extend(sorted(kaggle_input.glob("*/*")))
        candidates.extend(sorted(kaggle_input.glob("*/*/*")))
        for pattern in ("**/src", "**/config"):
            for hit in kaggle_input.glob(pattern):
                candidates.append(hit.parent)
        seen: set[Path] = set()
        for candidate in candidates:
            try:
                candidate = candidate.resolve()
            except Exception:
                continue
            if candidate in seen or not candidate.is_dir():
                continue
            seen.add(candidate)
            if _has_code(candidate):
                return candidate
    return start


PROJECT_ROOT = _find_repo_root(Path(__file__).resolve())
for _name in ("src",):
    _candidate = PROJECT_ROOT / _name
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402
from core_engine.application.ports.model import MolecularModelPort  # noqa: E402
from core_engine.application.use_cases.predict_molecule import (  # noqa: E402
    PredictMoleculeUseCase,
)
from core_engine.domain.models.candidate import CandidateMolecule  # noqa: E402
from core_engine.domain.models.spectrum import MSSpectrum  # noqa: E402
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import (  # noqa: E402
    RDKitAdapter,
)
from core_engine.infrastructure.data_sources.parquet_spectrum_repository import (  # noqa: E402
    ParquetSpectrumRepository,
)
from core_engine.infrastructure.ml_models.class1_spectral_matching import (  # noqa: E402
    SpectralMatchingStrategy,
)
from core_engine.infrastructure.ml_models.class2_library import (  # noqa: E402
    Class2LibraryStrategy,
)
from core_engine.infrastructure.ml_models.class3_generative import (  # noqa: E402
    Class3GenerativeStrategy,
)
from core_engine.services.ensemble_ranker import (  # noqa: E402
    DEFAULT_STRATEGY_WEIGHTS,
    EnsembleRanker,
)
from core_engine.services.submission_exporter import (  # noqa: E402
    KAGGLE_COLUMNS,
    KAGGLE_TOP_K,
    SubmissionExporter,
)

LOGGER = logging.getLogger("kaggle_offline_infer")

MONOISOTOPIC = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "S": 31.97207100,
    "P": 30.97376151,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "Na": 22.98976928,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "I": 126.904473,
}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_exact_mass(formula: str) -> float:
    if not formula:
        return float("nan")
    total = 0.0
    for symbol, count in _FORMULA_RE.findall(formula):
        n = int(count) if count else 1
        total += MONOISOTOPIC.get(symbol, 0.0) * n
    return total or float("nan")


# ---------------------------------------------------------------------------
# Lightweight strategy wrappers (same contract as notebook 04)
# ---------------------------------------------------------------------------


class _CachedClass1:
    def __init__(self, raw: SpectralMatchingStrategy) -> None:
        self._raw = raw
        self._lists: dict[str, list[CandidateMolecule]] = {}

    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        key = spectrum.spectrum_id
        if key not in self._lists:
            self._lists[key] = self._raw.predict(spectrum, top_k=KAGGLE_TOP_K)
        return self._lists[key][:top_k]


class _SortedCandidateLibrary:
    def __init__(self, candidates: Sequence[CandidateMolecule]) -> None:
        self._candidates = sorted(
            candidates, key=lambda c: c.exact_mass if c.exact_mass else float("inf")
        )
        self._masses = [c.exact_mass if c.exact_mass else float("inf") for c in self._candidates]

    def list_all(self, limit: int | None = None):
        return self._candidates[:limit] if limit is not None else list(self._candidates)

    def search_by_precursor_mz(self, precursor_mz, adduct, tolerance_ppm):
        if precursor_mz is None or precursor_mz <= 0:
            return []
        shift = adduct.mass_shift / max(adduct.charge, 1)
        low = precursor_mz * (1.0 - tolerance_ppm * 1e-6) - shift
        high = precursor_mz * (1.0 + tolerance_ppm * 1e-6) - shift
        lo = bisect_left(self._masses, low)
        hi = bisect_right(self._masses, high)
        return self._candidates[lo:hi]


class _EnsembleStrategy(MolecularModelPort):
    name = "ensemble"

    def __init__(self, strategies, ranker=None):
        self._strategies = strategies
        self._ranker = ranker or EnsembleRanker(top_k=KAGGLE_TOP_K)

    def predict(self, spectrum, top_k):
        predictions = {
            key: strategy.predict(spectrum, top_k=KAGGLE_TOP_K)
            for key, strategy in self._strategies.items()
        }
        return self._ranker.blend(predictions, spectrum=spectrum)[:top_k]


# ---------------------------------------------------------------------------
# Path detection
# ---------------------------------------------------------------------------


def _first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return None


def detect_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    kaggle_input = Path("/kaggle/input")
    kaggle_working = Path("/kaggle/working")

    comp_candidates: list[Path] = []
    if args.test_parquet:
        comp_candidates.append(Path(args.test_parquet))
    comp_candidates.extend(
        [
            kaggle_input / "enveda-casmi26-molecule-id-mass-spectra" / "test.parquet",
            kaggle_input / "casmi-2026" / "test.parquet",
            Path(settings.data.test_parquet),
            PROJECT_ROOT
            / "data"
            / "raw"
            / "enveda-CASMI26-molecule-id-mass-spectra"
            / "test.parquet",
        ]
    )
    if kaggle_input.exists():
        comp_candidates.extend(
            sorted(kaggle_input.glob("enveda-casmi26-molecule-id-mass-spectra/**/test.parquet"))
        )
        comp_candidates.extend(sorted(kaggle_input.glob("**/test.parquet")))

    test_parquet = _first_existing(comp_candidates)
    if test_parquet is None:
        raise FileNotFoundError("Could not locate test.parquet. Pass --test-parquet.")

    lib_candidates: list[Path] = []
    if args.library_parquet:
        lib_candidates.append(Path(args.library_parquet))
    lib_candidates.extend(
        [
            kaggle_input / "enveda-casmi2026-bundle" / "data" / "processed" / "library.parquet",
            kaggle_input / "enveda-casmi26-bundle" / "data" / "processed" / "library.parquet",
            kaggle_input / "enveda-casmi-library" / "library.parquet",
            kaggle_input / "casmi-2026-library" / "library.parquet",
            PROJECT_ROOT / "data" / "processed" / "library.parquet",
            Path(settings.data.processed_dir) / "library.parquet",
        ]
    )
    if kaggle_input.exists():
        lib_candidates.extend(
            sorted(kaggle_input.glob("enveda-casmi2026-bundle/**/library.parquet"))
        )
        lib_candidates.extend(sorted(kaggle_input.glob("**/library.parquet")))
    library_parquet = _first_existing(lib_candidates)

    train_parquet = None
    if library_parquet is None:
        train_candidates: list[Path] = []
        if args.train_parquet:
            train_candidates.append(Path(args.train_parquet))
        train_candidates.extend(
            [
                test_parquet.parent / "train.parquet",
                Path(settings.data.train_parquet),
                PROJECT_ROOT
                / "data"
                / "raw"
                / "enveda-CASMI26-molecule-id-mass-spectra"
                / "train.parquet",
            ]
        )
        if kaggle_input.exists():
            train_candidates.extend(sorted(kaggle_input.glob("**/train.parquet")))
        train_parquet = _first_existing(train_candidates)
        if train_parquet is None:
            raise FileNotFoundError(
                "Could not locate library.parquet or train.parquet. "
                "Pass --library-parquet/--train-parquet."
            )

    if args.output:
        output = Path(args.output)
    elif kaggle_working.exists():
        output = kaggle_working / "submission.csv"
    else:
        output = PROJECT_ROOT / "submission.csv"

    return {
        "test_parquet": test_parquet,
        "library_parquet": library_parquet,
        "train_parquet": train_parquet,
        "output": output,
    }


# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------


def load_library(paths: dict[str, Path | None]) -> pd.DataFrame:
    library_parquet = paths.get("library_parquet")
    cols = [
        "inchikey14",
        "inchikey",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "normalized_smiles",
        "molecular_formula",
    ]
    if library_parquet is not None:
        lib = pd.read_parquet(library_parquet)
        LOGGER.info("[lib] loaded library.parquet rows=%d from %s", len(lib), library_parquet)
        return lib
    train = paths["train_parquet"]
    LOGGER.info("[lib] building deduped library from train.parquet: %s", train)
    lib = pd.read_parquet(train, columns=cols)
    lib = lib[
        lib["normalized_smiles"].notna()
        & lib["inchikey14"].notna()
        & lib["molecular_formula"].notna()
        & lib["ms2_mzs"].apply(lambda v: len(v) > 1 if v is not None else False)
    ].drop_duplicates(subset="inchikey14", keep="first")[cols]
    LOGGER.info("[lib] built deduped library rows=%d", len(lib))
    return lib


def build_candidates(library_rows: pd.DataFrame) -> list[CandidateMolecule]:
    candidates: list[CandidateMolecule] = []
    records = library_rows.where(pd.notna(library_rows), None).to_dict(orient="records")
    for row in records:
        formula = str(row.get("molecular_formula") or "")
        candidates.append(
            CandidateMolecule(
                canonical_smiles=str(row.get("normalized_smiles") or ""),
                formula=formula,
                exact_mass=formula_exact_mass(formula),
                name=str(row.get("inchikey") or row.get("inchikey14") or ""),
                inchikey=str(row.get("inchikey") or "") or str(row.get("inchikey14") or ""),
                source="library",
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(args: argparse.Namespace) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass

    paths = detect_paths(args)
    LOGGER.info("[paths] %s", {k: str(v) for k, v in paths.items()})

    library_rows = load_library(paths)
    library_parquet = paths.get("library_parquet")
    if library_parquet is None:
        library_parquet = paths["output"].parent / "_library_tmp.parquet"  # type: ignore[operator]
        library_parquet.parent.mkdir(parents=True, exist_ok=True)
        library_rows.to_parquet(library_parquet, index=False)
        LOGGER.info("[lib] wrote temp library parquet: %s", library_parquet)

    adapter = RDKitAdapter(mol_dir=None)
    candidates = build_candidates(library_rows)
    LOGGER.info("[lib] candidates=%d", len(candidates))

    c1 = _CachedClass1(
        SpectralMatchingStrategy(
            parquet_path=library_parquet,
            match_tolerance_ppm=10.0,
            precursor_tolerance_ppm=20.0,
            max_reference_rows=5000,
        )
    )
    fp_cache: dict[str, set[int]] = {}
    shared_lib = _SortedCandidateLibrary(candidates)
    c2 = Class2LibraryStrategy(
        chemoinformatics=adapter,
        candidate_repository=shared_lib,
        spectral_model=c1,
        precursor_tolerance_ppm=20.0,
        tanimoto_weight=0.7,
        min_bit_coverage=0.5,
        fingerprint_cache=fp_cache,
        precursor_window_ppm=35.0,
    )
    c3 = Class3GenerativeStrategy(
        chemoinformatics=adapter,
        candidate_repository=shared_lib,
        spectral_model=c1,
        precursor_tolerance_ppm=20.0,
        formula_tolerance_ppm=25.0,
        loss_tolerance_ppm=15.0,
    )
    ensemble = _EnsembleStrategy(
        {"spectral-matching": c1, "class2-library": c2, "class3-generative": c3},
        ranker=EnsembleRanker(top_k=KAGGLE_TOP_K, weights=dict(DEFAULT_STRATEGY_WEIGHTS)),
    )

    test_repo = ParquetSpectrumRepository(paths["test_parquet"])
    use_case = PredictMoleculeUseCase(
        spectrum_repository=test_repo,
        model_ports={
            "spectral-matching": c1,
            "class2-library": c2,
            "class3-generative": c3,
            "ensemble": ensemble,
        },
        default_strategy="ensemble",
    )

    molecule_ids = test_repo.list_molecule_ids()
    if args.limit is not None:
        molecule_ids = molecule_ids[: args.limit]
    expected = 400 if args.limit is None else None

    exporter = SubmissionExporter(
        use_case,
        test_repo,
        strategy="ensemble",
        top_k=KAGGLE_TOP_K,
        expected_molecules=expected,
        verbose=False,
    )

    LOGGER.info("[run] molecules=%d (limit=%s)", len(molecule_ids), args.limit)
    rows_out: list[dict[str, str]] = []
    t0 = time.perf_counter()
    for i, mol in enumerate(molecule_ids, start=1):
        spectra = test_repo.get_spectra_by_molecule(mol)
        if not spectra:
            raise RuntimeError(f"No spectra for molecule_id={mol}")
        aggregated = exporter._aggregate_molecule_candidates(spectra)
        smiles = exporter._format_predictions(aggregated, KAGGLE_TOP_K)
        rows_out.append({"molecule_id": mol, "smiles": smiles})
        if i % 25 == 0 or i == 1 or i == len(molecule_ids):
            elapsed = time.perf_counter() - t0
            LOGGER.info(
                "[run] %d/%d elapsed=%.1fs avg=%.2fs/mol",
                i,
                len(molecule_ids),
                elapsed,
                elapsed / i,
            )

    summary = SubmissionExporter.verify_rows(rows_out, expected_molecules=expected)
    out = paths["output"]  # type: ignore[assignment]
    assert out is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=KAGGLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)

    elapsed = time.perf_counter() - t0
    LOGGER.info(
        "[run] wrote %s rows=%d elapsed=%.1fs summary=%s", out, len(rows_out), elapsed, summary
    )
    strict_validate_file(out, expected_molecules=expected)
    return out


def strict_validate_file(path: Path, expected_molecules: int | None = 400) -> dict:
    with path.open(newline="", encoding="utf-8") as fh:
        raw = fh.read()
    lines = raw.strip().splitlines()
    rows = list(csv.DictReader(lines))
    summary = SubmissionExporter.verify_rows(rows, expected_molecules=expected_molecules)

    counts: list[int] = []
    bad: list[tuple[str, str]] = []
    for row in rows:
        cell = row["smiles"]
        tokens = cell.split(";") if cell else []
        counts.append(len(tokens))
        if " " in cell or "\t" in cell:
            bad.append((row["molecule_id"], "space"))
        if any(t.strip() == "" for t in tokens):
            bad.append((row["molecule_id"], "empty"))
        if any(t.strip().lower() in {"nan", "none", "null"} for t in tokens):
            bad.append((row["molecule_id"], "null"))

    print("VALIDATION")
    print(f"row_count_data={len(lines) - 1}")
    print(f"header={lines[0]}")
    for idx, line in enumerate(lines[1:3], start=1):
        print(f"line{idx}={line[:220]}")
    print(
        f"smiles_count_min={min(counts) if counts else 0} "
        f"smiles_count_max={max(counts) if counts else 0}"
    )
    print(f"null_empty_space_bad_count={len(bad)} bad_sample={bad[:5]}")
    print(f"unique_molecule_ids={len(set(r['molecule_id'] for r in rows))}")
    if bad:
        raise SystemExit(f"Validation failed: {bad[:5]}")
    if lines[0] != "molecule_id,smiles":
        raise SystemExit(f"Bad header: {lines[0]}")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline CASMI 2026 inference")
    parser.add_argument("--test-parquet", type=Path, default=None)
    parser.add_argument("--train-parquet", type=Path, default=None)
    parser.add_argument("--library-parquet", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit molecules for smoke test")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_inference(args)


if __name__ == "__main__":
    main()
