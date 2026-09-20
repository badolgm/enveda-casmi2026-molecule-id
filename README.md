# 🧪 Enveda CASMI 2026 — Molecular Identification Console & Machine Learning Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Tests: 101 Passed](https://img.shields.io/badge/Tests-101%20Passed-brightgreen.svg)](tests/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Plataforma de grado industrial y motor de ensamblado quimioinformático diseñado para la identificación de estructuras moleculares a partir de datos de Espectrometría de Masas en Tándem (MS/MS), en el marco del reto **Enveda CASMI 2026 Kaggle Challenge**.

---

## 📌 Índice de Navegación Rápida para el Jurado

1. [🏛️ Visión General y Arquitectura del Sistema](#visión-general-y-arquitectura-del-sistema)
2. [📊 Notebooks Explicativos de Kaggle (Ejecutables)](#notebooks-explicativos-de-kaggle-ejecutables)
3. [🧪 Reporte Ejecutivo de Resultados y Métricas de Validación](#reporte-ejecutivo-de-resultados-y-métricas-de-validación)
4. [🧬 Tríada de Modelos Quimioinformáticos y Ensamble](#tríada-de-modelos-quimioinformáticos-y-ensamble)
5. [🖥️ Consola Interactiva SaaS (Streamlit Dashboard)](#consola-interactiva-saas-streamlit-dashboard)
6. [🛠️ Guía de Instalación y Replicabilidad Local](#guía-de-instalación-y-replicabilidad-local)
7. [📑 Documentación Técnica Completa](#documentación-técnica-completa)

---

## 🏛️ Visión General y Arquitectura del Sistema

El sistema implementa **Clean Architecture (Hexagonal Architecture)** para separar estrictamente la lógica de dominio quimioinformático de las interfaces de usuario e infraestructura de datos.

![Enveda CASMI Lab Glassmorphic Dashboard](assets/dashboard_preview.png)

### Fortalezas Clave

* **Cero Fugas de Memoria (Zero Memory Leak):** Consultas *perezosas* mediante **Polars LazyFrames** (`pl.scan_parquet`) sobre bibliotecas de referencia de más de 2.5 millones de espectros sin saturar la RAM.
* **Validación Cruzada Rigurosa (*Leak-Free CV*):** Agrupación estricta por huella dactilar `inchikey14` (`GroupKFold`) para prevenir la fuga de información de isómeros entre pliegues.
* **Evaluación Automatizada:** Suite completa con **101 pruebas unitarias e integradas aprobadas**.

---

## 📊 Notebooks Explicativos de Kaggle (Ejecutables)

Para revisar los procedimientos experimentales y la generación oficial de predicciones, acceda directamente a los notebooks del proyecto:

* 📖 [**Notebook 01: ETL, EDA y Validación GroupKFold**](notebooks/01_eda_spectral_analysis.ipynb) — Análisis exploratorio de masas **m/z**, adductos químicos, densidad de picos y pipeline de submisión.
* 📖 [**Notebook 02: Recuperación por Subestructuras (Clase 2)**](notebooks/02_class2_fingerprint_retrieval.ipynb) — Predicción de Morgan Fingerprints de 2048 bits y búsqueda por similitud de Tanimoto.
* 📖 [**Notebook 03: Modelo Generativo De Novo y Ensamble (Clase 3)**](notebooks/03_class3_ensemble_benchmark.ipynb) — Anotación de pérdidas neutras, reensamblaje de fórmulas **CHNOPS** y *benchmarking* del ensamble unificado.

---

## 🧪 Reporte Ejecutivo de Resultados y Métricas de Validación

Acceda al reporte completo con análisis detallados para el jurado en: **[📄 Reporte Ejecutivo de Resultados (EJECUTIVO_RESULTADOS.md)](docs/EJECUTIVO_RESULTADOS.md)**.

### Resumen de Desempeño en Validación Cruzada (*Tanimoto@25*)

| Estrategia de Modelo | Métrica *Tanimoto@25* Promedio | Coincidencia en Muestras Inéditas | Aporte al Top-25 Final |
|---|---|---|---|
| **Clase 1 (Spectral Entropy)** | 0.044 | Solo en biblioteca exacta | 50% (Peso Ensamble) |
| **Clase 2 (Morgan Fingerprints)** | 0.214 | Análogos cercanos | 35% (Peso Ensamble) |
| **Clase 3 (Generación De Novo)** | 0.158 | Estructuras inéditas | 15% (Peso Ensamble) |
| **🏆 Ensamble Blended Ranker** | **0.214 – 0.227** | **Máxima Cobertura** | **100% Ponderado** |

---

## 🧬 Tríada de Modelos Quimioinformáticos y Ensamble

1. **Clase 1 — Entropía Espectral:** Ponderación de entropía de Shannon sobre intensidades transformadas y penalización gaussiana por tolerancia de masa del ion precursor (±20 ppm).
2. **Clase 2 — Morgan Fingerprints & Tanimoto:** Mapeo de fragmentos MS/MS hacia vectores de bits de subestructuras (ECFP4) con comparación de Tanimoto vectorizada.
3. **Clase 3 — Generativo De Novo:** Mapeo de pérdidas neutras gaseosas (H₂O, CO₂, NH₃), reconstrucción guiada por fórmula y mutaciones dirigidas en RDKit.
4. **EnsembleRanker:** Fusión unificada de candidatos mediante la ecuación:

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

## 📑 Documentación Técnica Completa

* 🛠️ [**Masterdoc de Arquitectura (MASTERDOC.md)**](MASTERDOC.md) — Especificación de puertos, adaptadores y diseño de dominio Clean Architecture.
* 🗺️ [**Diagramas de Arquitectura y Flujo MS/MS (ARCHITECTURE.md)**](docs/architecture.md) — Diagramas ASCII del pipeline de datos y contratos de la competencia.
* 📜 [**Bitácora de Desarrollo (BITACORA.md)**](BITACORA.md) — Historial de sprints, pruebas y decisiones metodológicas.
* 🤖 [**AI Bootstrap Guide (AI_BOOTSTRAP.md)**](AI_BOOTSTRAP.md) — Guía de contexto para agilizar la integración con agentes IA y nuevos desarrolladores.
* 🔌 [**Especificación de la API REST (api_specs.md)**](docs/api_specs.md) — Contrato HTTP de la plataforma FastAPI.