# Documentación del proyecto

Este directorio centraliza la documentación técnica y de gobernanza del repositorio.

## Estructura

- `architecture/`
  - [`MASTERDOC.md`](architecture/MASTERDOC.md): especificación de arquitectura (Clean/Hexagonal), puertos/adaptadores y contratos de inferencia.
  - [`architecture.md`](architecture/architecture.md): diagramas de flujo MS/MS y mapa de componentes.
  - [`api_specs.md`](architecture/api_specs.md): contrato HTTP de la API FastAPI.
- `governance/`
  - [`BITACORA.md`](governance/BITACORA.md): bitácora de sprints y decisiones técnicas.
  - [`backlog_sprints.md`](governance/backlog_sprints.md): backlog y roadmap.
  - [`AI_BOOTSTRAP.md`](governance/AI_BOOTSTRAP.md): guía de contexto para agentes/desarrolladores que trabajan en el repo.
- `reports/`
  - [`EJECUTIVO_RESULTADOS.md`](reports/EJECUTIVO_RESULTADOS.md): reporte técnico de resultados y métricas de validación (benchmark local).

## Convenciones

- La documentación debe reflejar el estado verificable del código y los artefactos del repositorio.
- Las métricas y afirmaciones de rendimiento deben indicar su origen (benchmark local, CV, ejecución offline, etc.).
- Los enlaces internos deben usar rutas relativas dentro de `docs/` o desde la raíz del repositorio según corresponda.
