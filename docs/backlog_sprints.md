# Agile Sprint Plan & User Stories

## 1. Roadmap Overview

| Sprint | Theme | Deliverable |
| --- | --- | --- |
| S1 | Foundation | Hexagonal scaffold, config, logging, CI, docs, mock adapters |
| S2 | Spectra Platform | Parquet spectrum ingestion, validation, dashboard spectrum viewer |
| S3 | Inference | Class 1 retrieval strategy, use cases, submission export |
| S4 | Chemoinformatics | RDKit adapter, structure rendering, SMILES standardization |
| S5 | SaaS Platform | FastAPI v1, candidate table & structure views, telemetry |
| S6 | Hardening | Load/perf pass, integration tests, security, observability |
| S7+ | Advanced ML | Class 2/3 strategies, fine-tuning, Kaggle submission runs |

## 2. Epic & Story Backlog

### Epic E1 — Hexagonal Foundation (S1)

- **US-1.1** As a platform engineer, I want the repository scaffolded with DDD
  packages so that future features respect the dependency rule.
- **US-1.2** As a developer, I want environment configuration via Pydantic so
  that behaviour is reproducible across environments.
- **US-1.3** As an operator, I want structured JSON logs so that logs are
  machine-parseable.
- **US-1.4** As an engineer, I want the CI pipeline to run Black, Flake8, and
  Pytest so that quality gates are automated.

### Epic E2 — Spectra Ingestion (S2)

- **US-2.1** As a data scientist, I want to read competition spectra from
  Parquet via Polars/DuckDB so that ingestion scales horizontally.
- **US-2.2** As a chemist, I want to inspect a raw MS/MS spectrum (stem plot,
  base peak annotation, hover tooltips) in the dashboard.
- **US-2.3** As a data engineer, I want schema validation at the repository
  boundary so that malformed rows fail fast with clear errors.

### Epic E3 — Inference Engine (S3)

- **US-3.1** As a data scientist, I want a `PredictMoleculeUseCase` so that all
  callers share one orchestration path.
- **US-3.2** As a data scientist, I want a Class-1 retrieval strategy that
  screens candidates by precursor `m/z` and ranks by score decay.
- **US-3.3** As an engineer, I want a `GenerateSubmissionUseCase` that batches
  predictions into a submission Parquet for Kaggle.

### Epic E4 — Chemoinformatics (S4)

- **US-4.1** As a chemist, I want canonical SMILES with neutralization so that
  candidate structures are normalized.
- **US-4.2** As a chemist, I want 2D structure images rendered from SMILES so
  that candidates can be visually triaged.
- **US-4.3** As a data scientist, I want InChIKey, formula, and exact mass
  derivation from SMILES so that candidates are comparable across sources.

### Epic E5 — Scientific SaaS (S5)

- **US-5.1** As an analytical chemist, I want the glassmorphic dark dashboard
  (neon cyan/purple) so that the UI matches the product design concept.
- **US-5.2** As a researcher, I want a Top-25 prediction table with rank,
  SMILES, formula, exact mass, and score bars.
- **US-5.3** As an API consumer, I want `/api/v1/predict` and `/api/v1/spectra/*`
  endpoints so that external tools can drive inference.

### Epic E6 — Hardening (S6)

- **US-6.1** As an operator, I want graceful degradation when RDKit or model
  checkpoints are absent.
- **US-6.2** As an engineer, I want integration tests covering the full
  predict flow so that regressions are caught in CI.

### Epic E7 — Advanced ML (S7+)

- **US-7.1** As a data scientist, I want Class-2 library retrieval stubs wired
  to a real in-silico index.
- **US-7.2** As an ML engineer, I want a pluggable Class-3 generative strategy
  so that trained checkpoints can be swapped via configuration.

## 3. Definition of Done

- Feature is covered by unit and/or integration tests.
- `black --check src tests` and `flake8 src tests` pass.
- The feature respects ports/adapters and does not leak infrastructure into domain.
- UI changes mirror the dark glassmorphic design system.