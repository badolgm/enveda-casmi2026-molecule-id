# 🤖 AI Bootstrap Context & Architecture Guide — Enveda CASMI 2026

Welcome, AI Agent / Developer! Use this document as the single source of truth to instantly understand the repository state, environment constraints, and code conventions.

## 1. Quick Project Summary

* **Goal:** Rank Top-25 canonical SMILES candidates for query MS/MS spectra in the Enveda CASMI 2026 Kaggle Challenge.
* **Architecture:** Clean Architecture (Domain -> Application Use Cases -> Infrastructure Ports & Adapters -> App Presentation).
* **Stack:** Python 3.11+, Polars (LazyFrames for zero RAM leak), RDKit (chemoinformatics & 2D rendering), Streamlit (Glassmorphic dark dashboard), FastAPI, Pytest (101 passing tests).

## 2. Directory Map

* `src/core_engine/domain/`: Immutable business entities (`MSSpectrum`, `CandidateMolecule`).
* `src/core_engine/application/`: Ports (`MolecularModelPort`, `SpectrumRepositoryPort`) and use cases (`PredictMoleculeUseCase`).
* `src/core_engine/infrastructure/`:
  * `chemoinformatics/rdkit_adapter.py`: RDKit calculations (Morgan FP 2048-bit, MACCS, Tanimoto, 2D drawing).
  * `ml_models/`: Implementations for Class 1 (Spectral Entropy), Class 2 (Morgan FP Tanimoto), Class 3 (De Novo Generative).
  * `data_sources/`: Parquet streaming repository via Polars.
* `src/core_engine/services/`: `EnsembleRanker`, `SubmissionExporter`, `GroupKFold` validator.
* `notebooks/`: 01 (ETL/EDA/CV), 02 (Class 2 Fingerprints), 03 (Class 3 De Novo & Ensemble).

## 3. Strict Operating Rules for AI Agents

1. **Never load large Parquet files into memory eagerly.** Always use `pl.scan_parquet(...)` and lazy expressions.
2. **Do NOT run Git commands automatically** unless explicitly instructed by the user (no commit/push without explicit approval).
3. **Quality Gate:** Before declaring any task complete, verify code quality:
   * `python -m black --check src tests config`
   * `python -m flake8 src tests config` (max-line-length = 100, configured in `pyproject.toml` `[tool.flake8]`)
   * `python -m pytest -q` — all tests must pass (currently **101 passed**).
4. **Do not add emojis to source code** unless the user explicitly requests them.
5. **Never commit competition data** (`data/raw/*`, `data/processed/*`) or generated artifacts (`outputs/`); the `.gitignore` enforces this.

## 4. Key Conventions

* **Domain purity:** Domain entities/services must not import Polars, RDKit, Streamlit or FastAPI. Adapt those frameworks at the infrastructure/presentation edges.
* **Fast inference:** Spectrum repositories stream lazily; batch scoring uses vectorized expressions.
* **GroupKFold:** Validation must group by `inchikey14` to avoid isomer leakage between folds.
* **Ensemble naming contract:** `EnsembleRanker.blend(predictions)` only recognizes the strategy names `spectral-matching`, `class2-library`, `class3-generative`. Any dictionary key outside this set is dropped from the blend.
* **Submission schema:** `molecule_id` + `predictions` (exactly 25 space-separated canonical SMILES per row).

## 5. Recommended First Steps for a New Session

1. Read `../../README.md` (project overview) and `../architecture/MASTERDOC.md` (architecture spec).
2. Inspect `src/core_engine/application/ports.py` to understand the interfaces.
3. Check `tests/unit/core_engine/test_class3_ensemble.py` for the expected ensemble behavior.
4. Run the quality gate from section 3 to confirm a green baseline.