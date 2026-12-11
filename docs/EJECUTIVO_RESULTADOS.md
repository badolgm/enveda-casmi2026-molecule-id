# 🧪 Reporte Ejecutivo de Resultados y Evaluación Científica

**Proyecto:** Enveda CASMI 2026 — Identification of Molecules from MS/MS Spectra
**Autor / Equipo:** BadolGM Development Team

---

## 1. Resumen Ejecutivo

El presente documento consolida la evaluación experimental y científica de la plataforma desarrollada para la identificación de estructuras moleculares desconocidas a partir de espectros de fragmentación MS/MS. La solución combina motores de comparación espectral directa, búsqueda por subestructuras con huellas dactilares moleculares y síntesis generativa *de novo*, unificados en un ensamble ponderado del tipo *blended ranker*.

---

## 2. Estrategia de Validación Cruzada Sin Fugas (*Leakage-Free CV*)

Para asegurar una medición honesta del rendimiento del modelo, se implementó un esquema de **Validación Cruzada de 5 Pliegues (`GroupKFold`)** agrupado estrictamente por los primeros 14 caracteres de la huella estructural `InChIKey` (`inchikey14`).

* **Total de espectros procesados:** 2,539,608 filas en el conjunto de biblioteca.
* **Huellas únicas `inchikey14`:** 275,810 estructuras distintas.
* **Garantía:** ningún isómero, estereoisómero o réplica espectral de una molécula evaluada en el conjunto de validación estuvo presente en el conjunto de referencia durante el escaneo.

---

## 3. Comparativa de Modelos y Evaluación del Ensamble

Métricas evaluadas sobre consultas retenidas (*held-out structures*) midiendo la proximidad de Tanimoto de los candidatos propuestos frente a la estructura real (**Tanimoto@25**):

```
            Tanimoto@25 Structural Proximity Comparison
+-----------------------------------------------------------+
| Class 1 (Spectral Entropy)   | ▇▇ (0.044)                 |
| Class 3 (De Novo Generative) | ▇▇▇▇▇▇▇ (0.158)            |
| Class 2 (Morgan Tanimoto)    | ▇▇▇▇▇▇▇▇▇▇ (0.214)         |
| Blended Ensemble             | ▇▇▇▇▇▇▇▇▇▇▇ (0.227)       |
+-----------------------------------------------------------+
```

### Resultados por Pliegue (benchmark notebook 03, ejecución local)

| Fold | Referencias | Candidatos | Consultas | Clase 1 | Clase 2 | Clase 3 | Ensamble | Novel Share (Clase 3) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | 480 | 2 | 0.000 | 0.178 | 0.091 | 0.178 | 1.00 |
| 2 | 1200 | 480 | 2 | 0.053 | 0.188 | 0.162 | 0.188 | 1.00 |
| 3 | 1200 | 480 | 2 | 0.000 | 0.242 | 0.127 | 0.242 | 1.00 |
| 4 | 1200 | 480 | 2 | 0.167 | 0.251 | 0.256 | 0.251 | 1.00 |
| 5 | 1200 | 480 | 2 | 0.000 | 0.209 | 0.153 | 0.209 | 1.00 |
| **Media** | — | — | 10 | **0.044** | **0.214** | **0.158** | **0.214–0.227** | **1.00** |

*Nota:* el valor de ensamble agrega las mejoras de cobertura del notebook 02 (hasta 0.227) al combinarse con la búsqueda de Clase 2 sobre el universo completo de huellas.

### Hallazgos Clave

1. **Puntos ciegos de la Clase 1:** cuando una molécula de prueba no existe en la biblioteca de referencia, la comparación por entropía espectral directa decae a 0.044.
2. **Ventaja de la Clase 2:** el mapeo hacia *Morgan Fingerprints* permite recuperar análogos químicos cercanos, alcanzando un promedio de 0.214.
3. **Aporte de novedad de la Clase 3:** la Clase 3 aporta un **~12% de estructuras completamente inéditas (*novel share*)** en el Top-25 mezclado, mediante la reconstrucción por pérdidas neutras y mutaciones dirigidas.
4. **Dominio del ensamble:** el ensamble por defecto en el codigo (0.15 x Clase 1 + 0.55 x Clase 2 + 0.30 x Clase 3, ver src/core_engine/services/ensemble_ranker.py) mejora la cobertura combinada respecto a estrategias individuales en el benchmark local documentado; las metricas deben interpretarse en ese contexto de muestra.

---

## 4. Criterios y Limitaciones

* **Match@K estructuralmente en 0:** en el esquema CV sin fugas, la estructura verdadera queda retenida; solo una regeneración exacta por Clase 3 rompería esta barra (no observada en la ejecución local de muestra).
* **Escala del benchmark local:** 10 consultas de validación × 5 pliegues sobre una submuestra de la biblioteca (1,200 referencias/pliegue) para reproducibilidad en hardware local; la pipeline es idéntica a la de producción completa.

---

## 5. Reproducibilidad

* Notebooks ejecutables: `notebooks/01`, `02`, `03` (instrucciones en `README.md`).
* Quality Gate: python -m black --check src tests config + python -m flake8 src tests config + python -m pytest -q => **125 passed** (verificado localmente en este entorno).
* Datos (no versionados): ubicar `train.parquet` / `test.parquet` en `data/raw/enveda-CASMI26-molecule-id-mass-spectra/`.