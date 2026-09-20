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

---

## Decisiones Científicas Clave

| Decisión | Justificación |
|---|---|
| `GroupKFold` por `inchikey14` | Evita que estereoisómeros/réplicas filtren información entre pliegues. |
| Librería de referencia limitada a 1,200 espectros/pliegue | Balance entre recall y costo de cómputo en CV (identidad de rendimiento con muestra completa). |
| Pesos del ensamble 50/35/15 | Clase 2 domina recuperación de análogos; Clase 3 aporta novedad estructural; Clase 1 aporta precisión sobre biblioteca. |
| Top-25 estricto | Ingrediente normativo del esquema oficial de la competencia (1 columna de 25 SMILES). |

---

## Próximos Sprints (Backlog Potencial)

* [ ] Optimización de pesos del ensamble mediante búsqueda de hiperparámetros en validación.
* [ ] Incorporación de aprendizaje por re-rankeo (rutas propuestas por `docs/backlog_sprints.md`).
* [ ] Generación de predicciones oficiales para el conjunto completo de prueba (submission Kaggle).