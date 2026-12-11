# 🛠️ Masterdoc de Arquitectura y Especificación Técnica

Especificación **Clean Architecture** del sistema de identificación molecular para el reto **Enveda CASMI 2026**.

## 1. Patrón Arquitectónico (Clean Architecture / Hexagonal)

```
+-----------------------------------------------------------+
|                    Presentation Layer                     |
|     (Streamlit Glassmorphic Dashboard / FastAPI / Kaggle  |
|      Notebook Runners)                                     |
+-----------------------------+-----------------------------+
                              |
                              v
+-----------------------------------------------------------+
|                    Application Layer                      |
|   (PredictMoleculeUseCase, SubmissionExporter, Ranker)    |
+-----------------------------+-----------------------------+
                              |
                              v
+-----------------------------------------------------------+
|                       Domain Layer                        |
|          (MSSpectrum, CandidateMolecule, Adduct)          |
+-----------------------------+-----------------------------+
                              ^
                              |
+-----------------------------------------------------------+
|                   Infrastructure Layer                    |
|  (Class1 SpectralMatching, Class2 Library, Class3 De Novo,|
|   RDKitAdapter, Polars ParquetSpectrumRepository)         |
+-----------------------------------------------------------+
```

**Regla de dependencia:** el flujo de dependencias apunta *hacia adentro* (hacia el dominio). Ni el dominio ni la capa de aplicación conocen Polars, RDKit, Streamlit o FastAPI; estos quedan confinados en infraestructura y presentación.

## 2. Contrato de Entrada y Salida para Kaggle

* **Entrada:** `test.parquet` (1,213 espectros correspondientes a 400 moléculas únicas).
* **Salida Exigida (`submission.csv`):**
  * Columna `molecule_id`: identificador único de la molécula de prueba.
  * Columna `predictions`: cadena de texto con exactamente **25 SMILES canónicos** ordenados por relevancia y separados por espacio.

El servicio `SubmissionExporter` valida ambas invariantes (25 candidatos por fila, canonicalización con RDKit) antes de emitir el archivo.

## 3. Capa de Dominio

| Agregado / Entidad | Responsabilidad |
|---|---|
| `MSSpectrum` | Espectro MS/MS inmutable: precursor `m/z`, adducto, picos (masa, intensidad), embedding espectral. |
| `CandidateMolecule` | Molécula candidata: `canonical_smiles`, `inchikey`, fórmula, masa exacta, `score` por estrategia. |
| `Adduct` | Value object de adducto químico (p. ej. `[M+H]+`, `[M+Na]+`) con corrección de masa. |

## 4. Puertos (Application Layer)

| Puerto | Descripción |
|---|---|
| `MolecularModelPort` | Interfaz común de predicción (entrada: `MSSpectrum`; salida: lista de `CandidateMolecule`). |
| `SpectrumRepositoryPort` | Acceso *lazy* a bibliotecas de espectros sin cargar todo en RAM. |
| `UseCase: PredictMoleculeUseCase` | Orquesta las tres estrategias y el ensamble para producir el Top-25 final. |

## 5. Adaptadores (Infrastructure Layer)

| Adaptador | Tecnología | Rol |
|---|---|---|
| `class1_spectral_matching.py` | NumPy/Polars | Similitud espectral (entropía de Shannon por defecto o coseno modificado) con penalización gaussiana por ppm del precursor. |
| `class2_library.py` | RDKit + Polars | **Morgan Fingerprints 2048-bit (ECFP4/radius-2)** y ranking por Tanimoto vectorizado con ventana de precursor. |
| `class3_generative.py` | RDKit | Generación *de novo*: anotación de pérdidas neutras, reconstrucción CHNOPS y mutaciones dirigidas. |
| `rdkit_adapter.py` | RDKit | Fingerprints, Tanimoto, canonicalización, dibujo 2D (paleta CPK). |
| `parquet_spectrum_repository.py` | Polars LazyFrame | `pl.scan_parquet(...)` sin carga eager; acceso por espectro/molécula y listado de IDs. |

## 6. Servicios Compartidos

* `EnsembleRanker` — fusión ponderada de candidatos. Contrato estricto de claves:

```
predictions = {
    "spectral-matching": [...],   # Clase 1  (peso 0.15)
    "class2-library":     [...],  # Clase 2  (peso 0.55)
    "class3-generative":  [...],  # Clase 3  (peso 0.30)
}
blend(predictions)  # -> Top-25 rankeado; claves no reconocidas se descartan
```

* `GroupKFold` — validación cruzada sin fugas agrupada por los primeros 14 caracteres del `InChIKey`.
* `SubmissionExporter` — generación y validación del esquema oficial.

## 7. Metodología de Evaluación

* **Esquema:** `GroupKFold(n_splits=5)` sobre `inchikey14`.
* **Métricas:** Tanimoto@K (K ∈ {1, 5, 10, 25}), tasa de análogos (< 0.25), *novel share* (candidatos ausentes de la biblioteca) y match@K.
* **Caso Split-Leak:** cuando el grupo verdadero está retenido, match@K es estructuralmente 0; Tanimoto@25 mide proximidad química.

## 8. Stack Tecnológico

* **Lenguaje:** Python 3.11+ (tipado estricto).
* **Cómputo:** Polars (lazy), NumPy.
* **Quimioinformática:** RDKit.
* **Interfaz:** Streamlit (dashboard), FastAPI (API), Plotly (espectros).
* **Calidad:** Black 100-col, Flake8, Pytest (125 tests verificados localmente).

## 9. Referencias Cruzadas

* [`architecture.md`](architecture.md) — diagramas ASCII del flujo de datos MS/MS.
* [`api_specs.md`](api_specs.md) — contrato HTTP de la API REST.
* [`../governance/backlog_sprints.md`](../governance/backlog_sprints.md) — backlog ágil y roadmap.
* [`../governance/AI_BOOTSTRAP.md`](../governance/AI_BOOTSTRAP.md) — reglas operativas para agentes IA.
* [`../governance/BITACORA.md`](../governance/BITACORA.md) — historial cronológico de sprints.