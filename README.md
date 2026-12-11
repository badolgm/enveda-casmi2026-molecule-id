# 🧪 Enveda CASMI 2026 — Molecular Identification Console & Machine Learning Engine

![Banner oficial — Enveda CASMI 2026 Molecular Identification Console](assets/banner_casmi2026.png)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Tests: 125 Passed](https://img.shields.io/badge/Tests-125%20Passed-brightgreen.svg)](tests/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Plataforma de grado industrial y motor de ensamblado quimioinformático diseñado para la identificación de estructuras moleculares a partir de datos de Espectrometría de Masas en Tándem (MS/MS), en el marco del reto **Enveda CASMI 2026 Kaggle Challenge**.

> **Nota sobre la portada:** `assets/banner_casmi2026.png` es una portada visual del proyecto. El detalle técnico, las métricas verificables y el estado real de ejecución se documentan en este README y en los archivos enlazados (`docs/`, `notebooks/`, `src/`, `tests/`).

---

## 📌 Índice de Navegación Rápida para el Jurado

1. [🏛️ Visión General y Arquitectura del Sistema](#visión-general-y-arquitectura-del-sistema)
2. [📊 Notebooks y Script de Inferencia (Ejecutables / Offline)](#notebooks-y-script-de-inferencia-ejecutables--offline)
3. [🧪 Reporte Ejecutivo de Resultados y Métricas de Validación](#reporte-ejecutivo-de-resultados-y-métricas-de-validación)
4. [🧬 Tríada de Modelos Quimioinformáticos y Ensamble](#tríada-de-modelos-quimioinformáticos-y-ensamble)
5. [🖥️ Consola Interactiva SaaS (Streamlit Dashboard)](#consola-interactiva-saas-streamlit-dashboard)
6. [🛠️ Guía de Instalación y Replicabilidad Local](#guía-de-instalación-y-replicabilidad-local)
7. [🔎 Transparencia, Autoría y Alcance](#transparencia-autoría-y-alcance)
8. [📑 Documentación Técnica Completa](#documentación-técnica-completa)

---

## 🏛️ Visión General y Arquitectura del Sistema

El sistema implementa **Clean Architecture (Hexagonal Architecture)** para separar estrictamente la lógica de dominio quimioinformático de las interfaces de usuario e infraestructura de datos.

![Enveda CASMI Lab Glassmorphic Dashboard](assets/dashboard_preview.png)

*Vista previa de la consola Streamlit incluida en el repositorio (`assets/dashboard_preview.png`).*

### Fortalezas Clave

* **Cero Fugas de Memoria (Zero Memory Leak):** Consultas *perezosas* mediante **Polars LazyFrames** (`pl.scan_parquet`) sobre bibliotecas de referencia de más de 2.5 millones de espectros sin saturar la RAM.
* **Validación Cruzada Rigurosa (*Leak-Free CV*):** Agrupación estricta por huella dactilar `inchikey14` (`GroupKFold`) para prevenir la fuga de información de isómeros entre pliegues.
* **Evaluación Automatizada:** Suite completa con **125 pruebas aprobadas** (`python -m pytest -q`, verificado localmente).

---

## 📊 Notebooks y Script de Inferencia (Ejecutables / Offline)

Para revisar los procedimientos experimentales y la generación de predicciones, use los notebooks y el script incluidos en el repo:

* 📖 [**Notebook 01: EDA y análisis espectral**](notebooks/01_eda_spectral_analysis.ipynb) — Exploración de espectros MS/MS, m/z, aductos y preparación del flujo de trabajo.
* 📖 [**Notebook 02 (setup): Validación y esquema de submission**](notebooks/02_validation_setup.ipynb) — Configuración de validación y verificación del esquema de salida.
* 📖 [**Notebook 02 (Clase 2): Recuperación por subestructuras**](notebooks/02_class2_fingerprint_retrieval.ipynb) — Predicción/recuperación por Morgan Fingerprints (2048 bits) y similitud de Tanimoto.
* 📖 [**Notebook 03: Clase 3 De Novo + benchmark de ensamble**](notebooks/03_class3_ensemble_benchmark.ipynb) — Pérdidas neutras, reconstrucción CHNOPS y benchmark local del ensamble.
* 📖 [**Notebook 04: Submission oficial (ensemble Class 1+2+3)**](notebooks/04_official_submission.ipynb) — Genera `outputs/submission.csv` (o ruta configurada) con esquema Kaggle `molecule_id,smiles`.
* 📖 [**Notebook 05: Kaggle offline submission**](notebooks/05_kaggle_offline_submission.ipynb) — Variante orientada a ejecución offline (sin internet/instalación de paquetes).
* 📖 [**Notebook 06: Colab CV (MRR@25) + exportación**](notebooks/06_colab_cv_and_training.ipynb) — CV por `inchikey14` con MRR@25 y exportación de artefactos/pesos para revisión.

Script de inferencia offline (CLI): [`scripts/kaggle_offline_infer.py`](scripts/kaggle_offline_infer.py) — autodetecta rutas Kaggle/locales, ejecuta el ensamble y valida el CSV final (formato, conteos, tokens vacíos/nulos).

---

## 🧪 Reporte Ejecutivo de Resultados y Métricas de Validación

Acceda al reporte completo con análisis detallados para el jurado en: **[📄 Reporte Ejecutivo de Resultados (EJECUTIVO_RESULTADOS.md)](docs/EJECUTIVO_RESULTADOS.md)**.

### Resumen de Desempeño en Validación Cruzada (*Tanimoto@25*, benchmark local)

Las métricas siguientes provienen del benchmark local documentado en `docs/EJECUTIVO_RESULTADOS.md` y en los notebooks de validación/ensamble (`notebooks/02_class2_fingerprint_retrieval.ipynb`, `notebooks/03_class3_ensemble_benchmark.ipynb`). No representan una afirmación de leaderboard oficial de Kaggle.

| Estrategia de Modelo | Métrica *Tanimoto@25* promedio (benchmark local) | Comportamiento observado | Peso por defecto en el ensamble |
|---|---:|---|---:|
| **Clase 1 (Spectral Entropy / Coseno)** | 0.044 | Mejor cuando existe evidencia espectral cercana en biblioteca | 15% (`spectral-matching`) |
| **Clase 2 (Morgan Fingerprints + Tanimoto)** | 0.214 | Recupera análogos estructurales cercanos | 55% (`class2-library`) |
| **Clase 3 (Generación De Novo)** | 0.158 | Aporta candidatos novedosos/generados por reglas | 30% (`class3-generative`) |
| **🏆 Ensamble Blended Ranker** | **0.214 – 0.227** | Mayor cobertura al combinar señales | **100% (15/55/30)** |

---

## 🧬 Tríada de Modelos Quimioinformáticos y Ensamble

1. **Clase 1 — `spectral-matching` (entropía/coseno espectral):** comparación de picos MS/MS contra referencias (Parquet/repositorio) con similitud por **entropía espectral** (por defecto) o **coseno modificado**, penalizada por acuerdo de precursor (tolerancia ppm configurable; en la inferencia offline se usa 20 ppm de precursor).
2. **Clase 2 — `class2-library` (Morgan Fingerprints + Tanimoto):** predicción/votación de fingerprint (ECFP4, 2048 bits) a partir de vecinos espectrales o fallback por hash de picos, y ranking por Tanimoto con ventana de precursor y caché de fingerprints.
3. **Clase 3 — `class3-generative` (De Novo por reglas):** anotación de pérdidas neutras, enumeración/reconstrucción CHNOPS guiada por fórmula y mutaciones RDKit deterministas como fallback; filtra por compatibilidad de precursor.
4. **`EnsembleRanker` (blend score + desempate precursor-aware):** fusión ponderada de candidatos, normalización min-max por estrategia, deduplicación por InChIKey14/SMILES y desempate por error de masa/aducto cuando hay empates cercanos.

Pesos por defecto (alineados con `src/core_engine/services/ensemble_ranker.py` y usados por `scripts/kaggle_offline_infer.py`):

```
Score = 0.15 * S_{Clase 1}  +  0.55 * S_{Clase 2}  +  0.30 * S_{Clase 3}
```

---

## 🖥️ Consola Interactiva SaaS (Streamlit Dashboard)

El sistema incluye un entorno interactivo en Streamlit con interfaz *Glassmorphism* para inspección espectral en tiempo real:

```bash
# Iniciar el laboratorio interactivo (hot-reload activado con --server.runOnSave)
python -m streamlit run src/platform_app/dashboard/app.py --server.runOnSave true
```

* Visualización interactiva de espectros MS/MS con Plotly.
* Renderizado dinámico de estructuras moleculares 2D con RDKit (paleta científica CPK).
* Evaluación inmediata de confianza e inspección de candidatos SMILES.

---

## 🛠️ Guía de Instalación y Replicabilidad Local

```bash
# 1. Crear y activar el entorno virtual
python -m venv .venv
.venv\Scripts\activate            # Windows (bash: source .venv/bin/activate)

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. (Opcional) Colocar los datos de la competencia en:
#    data/raw/enveda-CASMI26-molecule-id-mass-spectra/

# 4. Ejecutar la validación de calidad (Quality Gate)
python -m black --check src tests config
python -m flake8 src tests config
python -m pytest -q

# 5. Lanzar la consola científica (hot-reload al guardar cambios)
python -m streamlit run src/platform_app/dashboard/app.py --server.runOnSave true
```

---

## 🔎 Transparencia, Autoría y Alcance

### Autoría propia (este repositorio)

- **Arquitectura y orquestación:** diseño Clean/Hexagonal, puertos/adaptadores, casos de uso (`src/core_engine/application/`), composición de servicios y API/dashboard (`src/platform_app/`).
- **Lógica de dominio y ranking:** modelos de dominio, ranking/deduplicación por InChIKey14, desempate precursor-aware, evaluación (MRR@k, GroupKFold por `inchikey14`) y exportación/validación de submission (`src/core_engine/domain/`, `src/core_engine/services/`).
- **Estrategias implementadas en el repo:** `spectral-matching` (Clase 1), `class2-library` (Clase 2) y `class3-generative` (Clase 3), más el `EnsembleRanker`.
- **Notebooks/scripts de operación:** notebooks `01`–`06` y `scripts/kaggle_offline_infer.py` para ejecución/reproducción offline.

### Componentes de terceros / externos

- **Librerías:** Python, Polars, NumPy, RDKit, FastAPI, Streamlit, Plotly, Pytest, Black, Flake8, etc. (ver `requirements.txt` / `pyproject.toml`).
- **Datos del reto:** los archivos de competencia (por ejemplo `train.parquet` / `test.parquet`) no se versionan en este repo; se esperan en rutas locales/Kaggle.
- **Reto/benchmark:** CASMI 2026 / Enveda es el marco del desafío; este repositorio implementa una solución propia para ese contexto.

### Límites y estado verificable

- **Tests verificados localmente en este entorno:** `125 passed` (`python -m pytest -q`).
- **Métricas reportadas:** las tablas de Tanimoto@25 son resultados de benchmark local documentados en notebooks/docs; deben interpretarse como evidencia experimental del repo, no como resultado oficial de leaderboard.
- **Portada (`assets/banner_casmi2026.png`):** imagen válida PNG (560×280) incorporada como portada visual. Cualquier texto pequeño/etiqueta dentro de la imagen debe considerarse ilustrativo; la fuente de verdad para métricas, rutas y estado técnico es el código y la documentación versionada.

## 📑 Documentación Técnica Completa

* 🛠️ [**Masterdoc de Arquitectura (MASTERDOC.md)**](MASTERDOC.md) — Especificación de puertos, adaptadores y diseño de dominio Clean Architecture.
* 🗺️ [**Diagramas de Arquitectura y Flujo MS/MS (ARCHITECTURE.md)**](docs/architecture.md) — Diagramas ASCII del pipeline de datos y contratos de la competencia.
* 📜 [**Bitácora de Desarrollo (BITACORA.md)**](BITACORA.md) — Historial de sprints, pruebas y decisiones metodológicas.
* 🤖 [**AI Bootstrap Guide (AI_BOOTSTRAP.md)**](AI_BOOTSTRAP.md) — Guía de contexto para agilizar la integración con agentes IA y nuevos desarrolladores.
* 🔌 [**Especificación de la API REST (api_specs.md)**](docs/api_specs.md) — Contrato HTTP de la plataforma FastAPI.