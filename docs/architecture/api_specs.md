# API Specification (OpenAPI)

The FastAPI service exposes its OpenAPI schema interactively at `/docs`
(Swagger UI) and `/redoc`. This document summarises the contract.

Base URL: `http://{host}:{port}`. Default `--port 8000`.

## Endpoints

### GET `/health`

Infrastructure liveness probe.

| Field | Type | Description |
| --- | --- | --- |
| `status` | string | Always `"ok"` when the service responds. |
| `service` | string | Application name. |
| `version` | string | Deployed API version. |

### GET `/api/v1/spectra/{spectrum_id}`

Return a single MS/MS spectrum and its metadata.

**Responses**

- `200` `application/json` — spectrum payload:
  - `spectrum_id: string`
  - `precursor_mz: number`
  - `adduct: string`
  - `neutral_mass: number`
  - `peaks: array[{mz, intensity}]`
  - `metadata: object`
- `404` — unknown spectrum id.

### POST `/api/v1/predict`

Run the predict use case against a spectrum and return ranked candidates.

**Request body (`application/json`)**

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `spectrum_id` | string | no | Resolve an existing spectrum instead of inline peaks. |
| `peaks` | array[{mz, intensity}] | if no `spectrum_id` | Raw MS/MS peak list. |
| `precursor_mz` | number | yes | Precursor m/z of the MS/MS. |
| `adduct` | string | no | Adduct name, e.g. `[M+H]+` (default from config). |
| `strategy` | string | no | Strategy name override, e.g. `class1-retrieval`. |
| `top_k` | integer | no | Number of candidates (default 25). |

**Responses**

- `200` `application/json`:
  - `spectrum_id: string`
  - `strategy: string`
  - `latency_ms: number`
  - `candidates: array[{rank, smiles, formula, exact_mass, name, inchikey, source, score}]`
- `422` — validation error (FastAPI default).

### GET `/api/v1/structures/{smiles}/image`

Render a 2D structure PNG from a canonical SMILES string (URL-encoded).

**Responses**

- `200` `image/png` — structure image.
- `503` — RDKit unavailable.

## Error Model

Error responses use FastAPI standard shapes:

```json
{ "detail": "human readable message" }
```

## Deployment

- Docker-hosted Uvicorn on `0.0.0.0:8000`.
- CORS defaults to `*` for local research; restrict via `MOLID_API_ALLOWED_ORIGINS` in production.