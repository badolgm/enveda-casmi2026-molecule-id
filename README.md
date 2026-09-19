# Enveda CASMI 2026 — Molecule ID From Mass Spectra

Production-grade molecule identification platform for the **Enveda CASMI 2026**
Kaggle competition, wrapped in a futuristic scientific SaaS dashboard.

## Architecture

Hexagonal (ports-and-adapters) codebase organised into two bounded contexts:

- **`core_engine`** — ML & chemoinformatics inference engine (domain, application,
  infrastructure layers).
- **`platform_app`** — FastAPI REST API + Streamlit dark glassmorphic dashboard.

Domain logic has zero dependencies on frameworks, data formats, or UI
technology. See `docs/architecture.md` for the full specification, `docs/api_specs.md`
for the API contract, and `docs/backlog_sprints.md` for the agile plan.

## Layout

```
src/
├── core_engine/        # Bounded Context 1: inference engine (DDD)
│   ├── domain/         #   entities, value objects, pure services
│   ├── application/    #   ports + use cases
│   └── infrastructure/ #   Polars/DuckDB, RDKit, model strategy adapters
└── platform_app/       # Bounded Context 2: dashboard & API
    ├── api/            #   FastAPI (v1 endpoints)
    └── dashboard/      #   Streamlit glassmorphic UI
config/                 # Pydantic settings + JSON logging
docs/                   # architecture, API specs, sprint backlog
notebooks/              # exploratory analysis only
tests/                  # unit + integration suites
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (bash: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .                  # editable install so uvicorn/streamlit resolve the src packages

# REST API
uvicorn platform_app.api.main:app --reload --port 8000
# OpenAPI: http://localhost:8000/docs

# Dashboard
streamlit run src/platform_app/dashboard/app.py
```

## Quality Gate

```bash
black --check src tests
flake8 src tests
pytest -q
```

The CI workflow (`.github/workflows/ci.yml`) runs all three steps on every push
to `main` and on pull requests.

## Scripts

- `GET /health` — liveness.
- `GET /api/v1/spectra` · `GET /api/v1/spectra/{id}` — spectrum access.
- `POST /api/v1/predict` — ranked candidate inference (Top-N SMILES).
- `GET /api/v1/structures/{smiles}/image` — 2D structure PNG.

## Notes

- `data/` is `.gitignore`d; drop the competition Parquet files into `data/raw/`.
- Strategies for CASMI class 2 (in-silico library retrieval) and class 3
  (generative) are versioned contracts with explicit `NotImplementedError`
  payloads — wire the concrete implementations in a later sprint.