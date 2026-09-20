# 📜 Bitácora de Desarrollo y Sprints — Enveda CASMI 2026

Registro cronológico de sprints, fases y decisiones científicas del proyecto.

---

## [Sprint 1] — Core Domain, Polars ETL & Glassmorphic Dashboard

* Implementación de la arquitectura base **Clean Architecture** desacoplada por puertos y adaptadores (dominio, aplicación, infraestructura, presentación).
* ETL ultra-eficiente con **Polars LazyFrames** (`pl.scan_parquet`) para evitar fugas de memoria sobre los **2,539,608 espectros** del conjunto de entrenamiento.
* Construcción del Dashboard interactivo en Streamlit con tema oscuro *Glassmorphism*, gráficos de espectros Plotly y visualización 2D de moléculas en RDKit con paleta de colores CPK.
* Exposición de la API REST con FastAPI (`src/platform_app/api/`).

## [Sprint 2] — Clase 1, Validación GroupKFold y Exporter de Kaggle

* Implementación de la estrategia de Clase 1 basada en similitud por **Entropía Espectral de Shannon** y **Coseno Modificado**.
* Estrategia de validación cruzada *leakage-free* mediante `GroupKFold(n_splits=5)` agrupada por la huella de isómeros `inchikey14` (**275,810 estructuras únicas**).
* Creación del servicio `SubmissionExporter` para la generación y validación estricta del esquema `submission.csv` (400 moléculas del conjunto de prueba).

## [Sprint 3] — Clase 2 (Morgan Fingerprints & Tanimoto)

* Desarrollo del motor de búsqueda por subestructuras de la Clase 2 en `class2_library.py`.
* Extracción de **Morgan Fingerprints de 2048 bits** (ECFP4) y llaves MACCS mediante RDKit.
* Incremento de la proximidad estructural promedio (Tanimoto@25) de **0.053** a **0.227** en muestras no vistas.

## [Sprint 4] — Clase 3 (Generativo De Novo), EnsembleRanker y 101 Tests

* Desarrollo del motor generativo De Novo en `class3_generative.py`: anotación de pérdidas neutras (H₂O, CO₂, NH₃), reensamblaje de fórmulas **CHNOPS** y mutaciones dirigidas en RDKit.
* Implementación del servicio de ensamble ponderado `EnsembleRanker`:

```
Score = 0.50 * S_Clase1  +  0.35 * S_Clase2  +  0.15 * S_Clase3
```

* Notebook de *benchmarking* ejecutable (`notebooks/03_class3_ensemble_benchmark.ipynb`) con validación cruzada sin fugas y ablaciones por consulta.
* Suite de calidad automatizada ampliada a **101 pruebas unitarias e integradas pasadas al 100%**.
* *Bug corregido en Sprint 4:* las claves del dict de predicciones en el notebook deben usar los nombres de estrategia registrados (`spectral-matching`, `class2-library`, `class3-generative`) para que `blend()` no descarte el ensamble.

## [Sprint 5] — Optimización de Pesos, Re-Rankeo Precursor-Aware y Tie-Breaking

* **Búsqueda de pesos del ensamble** (grid de 231 tríos, paso 0.05) sobre el CV GroupKFold de 600 `inchikey14` (20 consultas held-out, seed reproducible). Objetivo **S@25** (suma de Tanimoto del top-25). La superficie es plana: Class 2 domina (S@25=3.043); el óptimo interior que mantiene las tres estrategias vivas es **0.15 / 0.55 / 0.30** (S@25=2.977, 2% por debajo del óptimo crudo).
* **Nuevo servicio `rank_candidates`** (`domain/services/candidate_ranking.py`): desempate por **error de masa ppm adduct-aware** y **compatibilidad de aducto** en grupos de empate (umbral 1e-4), aplicado en Class 1, Class 2, Class 3 y en `EnsembleRanker.blend(..., spectrum=...)`.
* Class 1 con **memoización por (spectrum_id, top_k)**; Class 2 con **`fingerprint_cache`** (bits Morgan por SMILES, reutilizados entre consultas) y **ventana precursora** (`precursor_window_ppm`) para escalar a la librería completa (275,810 estructuras).
* Pesos por defecto actualizados: `spectral-matching` 0.15, `class2-library` 0.55, `class3-generative` 0.30.

---

## Decisiones Científicas Clave

| Decisión | Justificación |
|---|---|
| `GroupKFold` por `inchikey14` | Evita que estereoisómeros/réplicas filtren información entre pliegues. |
| Librería de referencia limitada a 1,200 espectros/pliegue | Balance entre recall y costo de cómputo en CV (identidad de rendimiento con muestra completa). |
| Pesos del ensamble 15/55/30 | Grid search S@25 (Sprint 5): Class 2 domina la recuperación; el interior óptimo 0.15/0.55/0.30 retiene aportes de Class 1 (biblioteca completa) y Class 3 (novedad estructural). |
| Top-25 estricto | Ingrediente normativo del esquema oficial de la competencia (1 columna de 25 SMILES). |

---

## Próximos Sprints (Backlog Potencial)

* [x] Optimización de pesos del ensamble mediante búsqueda de hiperparámetros en validación (Sprint 5).
* [ ] Incorporación de aprendizaje por re-rankeo (rutas propuestas por `docs/backlog_sprints.md`).
* [ ] Generación de predicciones oficiales para el conjunto completo de prueba (submission Kaggle).