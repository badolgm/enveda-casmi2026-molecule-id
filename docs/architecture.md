# System Architecture

## 1. Executive Summary

The **Enveda CASMI 2026 Molecule ID** platform is a production-grade system that
identifies molecular structures from MS/MS mass spectra and exposes the results
through a scientific SaaS dashboard for analytical chemists.

The codebase is organised around two **bounded contexts**:

1. **`core_engine`** — the ML & chemoinformatics inference engine (Kaggle pipeline).
2. **`platform_app`** — the scientific dashboard and REST API.

Both contexts are implemented as **hexagonal (ports-and-adapters)** systems, so
the domain logic is fully decoupled from data source formats, ML frameworks, and
UI technologies. The architecture follows Domain-Driven Design (DDD), SOLID
principles, and Clean Code standards.

## 2. Design Principles

| Principle | Application |
| --- | --- |
| Domain-Driven Design | Tactical patterns (Entities, Value Objects, Domain Services, Repositories) inside bounded contexts. |
| Hexagonal / Ports & Adapters | Application core depends only on abstract ports; infrastructure implements adapters. |
| Dependency rule | Dependencies point inward: `infrastructure -> application -> domain`. |
| SOLID | Single-responsibility use cases, interface segregation via ports, inversion via dependency injection. |
| Clean Code | Small focused modules, descriptive names, type hints, concise docstrings, pure domain functions. |
| International documentation | Architecture, sprint backlog, and OpenAPI specifications are all versioned in `docs/`. |

## 3. Hexagonal Map

```
                            core_engine (Bounded Context 1)
 ┌─────────────────────────────────────────────────────────────────┐
 │ DOMAIN                                                          │
 │  models: MSSpectrum, Peak, CandidateMolecule, Adduct (VOs)      │
 │  services: SpectralEntropy, Entropy Similarity, m/z Matching    │
 ├─────────────────────────────────────────────────────────────────┤
 │ APPLICATION                                                     │
 │  ports: SpectrumRepositoryPort, CandidateRepositoryPort,        │
 │         MolecularModelPort, SubmissionExporterPort              │
 │  use_cases: PredictMoleculeUseCase, GenerateSubmissionUseCase   │
 ├─────────────────────────────────────────────────────────────────┤
 │ INFRASTRUCTURE   (adapters implementing the ports)              │
 │  data_sources:     ParquetSpectrumRepository, InMemoryRepos     │
 │  chemoinformatics: RDKitAdapter, SmilesStandardizer            │
 │  ml_models:        Class1RetrievalStrategy, Class2Library       │
 │                    Strategy, Class3GenerativeStrategy,          │
 │                    Class1RetrievalStrategy registry             │
 └─────────────────────────────────────────────────────────────────┘
                              ▲
                              |  (port contracts)
 ┌────────────────────────────┴────────────────────────────────────┐
 │ platform_app (Bounded Context 2)                                │
 │  api: FastAPI (/api/v1)  ->  invokes core_engine use cases      │
 │  dashboard: Streamlit UI  ->  spectrum viewer, structure, table │
 └─────────────────────────────────────────────────────────────────┘
```

Bounded contexts communicate through the published **application ports** of
`core_engine`; they never reach into one another's internals.

## 4. Domain Model (Tactical DDD)

### Entities

- **`MSSpectrum`** — an entity with identity (`spectrum_id`). It owns its
  precursor ion (`precursor_mz`), adduct, peak list, and open metadata.

### Value Objects

- **`Peak`** — an immutable `(m/z, intensity)` pair.
- **`Adduct`** — a named ionisation species: mass shift + charge. Provides
  `neutral_mass_from_precursor(m/z, ...)` and the inverse.
- **`CandidateMolecule`** — a molecular hypothesis: canonical SMILES, molecular
  formula, exact neutral mass, name, InChIKey, provenance, and a match score.
  It knows how to compute its expected precursor `m/z` for a given adduct.

### Domain Services (pure algorithms)

- **Spectral entropy** — information-theoretic measure of spectral complexity.
- **Entropy-augmented dot-product similarity** — matchms-style spectral
  similarity used to rank candidates.
- **m/z matching** — tolerance-aware peak matching in both Dalton and ppm space.

## 5. Ports & Adapters

### Ports (defined by the application layer)

- `SpectrumRepositoryPort` — fetch spectra by id or iterate all.
- `CandidateRepositoryPort` — search candidate libraries by precursor `m/z` or formula.
- `MolecularModelPort` — predict/rank candidate molecules for a spectrum.
- `SubmissionExporterPort` — persist submissions to disk (Parquet/CSV).

### Adapters (infrastructure layer)

- `ParquetSpectrumRepository` — high-throughput reads via **Polars/DuckDB**.
- `InMemoryCandidateRepository` / `InMemorySpectrumRepository` — deterministic
  mock adapters for development, tests, and the demo dashboard.
- `RDKitAdapter` — canonicalization, formula/exact-mass derivation, InChIKey,
  and 2D structure rendering (PNG).
- `SmilesStandardizer` — canonical SMILES with mild neutralization.
- `Class1RetrievalStrategy` — retrieval against the candidate library
  (CASMI class 1). Uses precursor `m/z` screening followed by score decay.
- `Class2LibraryStrategy` — retrieval against public in-silico libraries
  (contract scaffold; real index to be wired in a later sprint).
- `Class3GenerativeStrategy` — generative/neural strategy (contract scaffold;
  pluggable checkpoint interface).

## 6. Data Flow

**Inference pipeline (Kaggle submit):**

```
spectra.parquet ─► ParquetSpectrumRepository ─► ValidateMSSpectrum
                                                     │
                                                     ▼
GenerateSubmissionUseCase ──► PredictMoleculeUseCase ──► MolecularModelPort
                                                     │        (strategy per class)
                                                     ▼
                                        scoring + ranking (domain services)
                                                     │
                                                     ▼
                                    SubmissionExporterPort ─► submission.parquet
```

**Dashboard / API query path:**

```
Streamlit/FastAPI ─► PredictMoleculeUseCase ─► InMemory adapters (dev)
                                     │
                                     ▼
              ranked CandidateMolecule list ─► Plotly spectrum + 2D structure
```

## 7. Cross-cutting Concerns

- **Configuration**: `config/settings.py` (Pydantic `BaseSettings`, `MOLID_` env prefix).
- **Observability**: `config/logging.py` structured JSON logger.
- **Sanity**: `tests/` unit + integration; CI enforces Black, Flake8, Pytest.
- **Reproducibility**: `requirements.txt` / `pyproject.toml` pin core deps.

## 8. Running the Platform

```bash
pip install -r requirements.txt
# API
uvicorn platform_app.api.main:app --reload --port 8000
# Dashboard
python -m streamlit run src/platform_app/dashboard/app.py --server.runOnSave true
# Quality gate
black --check src tests && flake8 src tests && pytest -q
```

## 9. MS/MS Data Flow — ASCII Diagrams

### 9.1 End-to-End Molecular Identification Pipeline

```
 train.parquet ──► Polars LazyFrame scan ──► spectrum normalisation
        │                                     (peak pick, adduct, m/z)
        ▼
 ┌─────────────────────────── Spectrum Preprocessing ───────────────────────────┐
 │  precursor m/z · adduct correction · intensity scaling · spectral entropy    │
 └───────────────────────────────────┬──────────────────────────────────────────┘
                                     ▼
                       ┌─────────────────────────┐
                       │  PredictMoleculeUseCase │
                       └───────────┬─────────────┘
         ┌───────────────┬─────────┴──────────┬────────────────┐
         ▼               ▼                    ▼                │
 ┌─────────────┐ ┌──────────────┐ ┌──────────────────┐        │
 │ CLASE 1     │ │ CLASE 2      │ │ CLASE 3          │        │
 │ Spectral    │ │ Morgan FP    │ │ De Novo          │        │
 │ Entropy     │ │ 2048-bit +   │ │ generative       │        │
 │ + Coseno    │ │ Tanimoto     │ │ (neutral losses, │        │
 │ modificado  │ │ vectorizado  │ │  CHNOPS + mut.)  │        │
 │             │ │              │ │                  │        │
 │ w = 0.50    │ │ w = 0.35     │ │ w = 0.15         │        │
 └──────┬──────┘ └──────┬───────┘ └────────┬─────────┘        │
        └───────────────┴──────────────────┴──────────────────┘
                                     │
                                     ▼
                        ┌─────────────────────────┐
                        │   EnsembleRanker.blend  │
                        │   Top-25 candidates     │
                        └───────────┬─────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │ SubmissionExporter      │
                        │ molecule_id + 25 SMILES │
                        └───────────┬─────────────┘
                                     ▼
                             submission.csv
```

### 9.2 Class-3 Generative Engine Detail

```
[M+H]+ precursor 110.0600 m/z ──► neutral-loss annotation
                                     │ CO (27.9948) · HCN (27.0108) · NH3 (17.0264)
                                     ▼
                    CHNOPS formula candidates within 25 ppm
                                     │  C6H7NO  exact=109.052764  ppm=+0.37
                                     ▼
         scaffold recall ──► fragment reassembly ──► mutation fallback
            (19)                (2)                    (18)      [pre-dedup tiers]
                                     │
                                     ▼
           25 candidates in ~107 ms  ──► canonical SMILES ──► EnsembleRanker
```

### 9.3 Leakage-Free Cross-Validation

```
GroupKFold(n_splits=5) agrupado por inchikey14 (275,810 estructuras únicas)
┌────────┬────────┬────────┬────────┬────────┐
│ fold 1 │ fold 2 │ fold 3 │ fold 4 │ fold 5 │
│ 1200   │ 1200   │ 1200   │ 1200   │ 1200   │   referencias (lazy scan)
│ 480    │ 480    │ 480    │ 480    │ 480    │   candidatos
│ 2      │ 2      │ 2      │ 2      │ 2      │   consultas held-out
└────────┴────────┴────────┴────────┴────────┘
        metric per fold: Tanimoto@25 · novel share · match@K (estructural 0)
```

### 9.4 Component & Deployment Map

```
+----------------+      +------------------+      +----------------------+
|  Streamlit     |      |  FastAPI         |      |  Kaggle Notebook     |
|  Glassmorphic  | ───► |  /api/v1         | ───► |  Runner (01/02/03)   |
|  Dashboard     |      |  PredictMolecule |      |  + EnsembleRanker    |
+----------------+      +------------------+      +----------------------+
                                │
                                ▼
                 +──────────────────────────────+
                 |  core_engine (Clean Arch.)   |
                 |  domain · application · infra|
                 +──────────────────────────────+
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
        +──────────────────+         +──────────────────+
        | RDKitAdapter     |         | Polars Spectrum  |
        | FP2048 · Tanimoto│         | Repository (lazy)│
        | · 2D drawing     |         | pl.scan_parquet  |
        +──────────────────+         +──────────────────+
```