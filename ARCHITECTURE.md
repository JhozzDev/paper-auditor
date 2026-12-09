# Arquitectura — paper-auditor

Documento de inspección (Fase A) y plan de generalización (Fase B).
El sistema es **general-purpose**: ningún módulo debe depender de un paper,
autor, disciplina, variable, tabla o valor concreto. Toda decisión se deriva
de los documentos, la metadata y los recursos disponibles.

## 1. Pipeline actual (`review.py`, orquestador lineal)

Cada etapa está aislada con `try/except` (`_stage`); un fallo se registra en
`metadata.stage_errors`/`limitations` y el run siempre produce un dossier
válido en `dossier.json` + `dossier.md` + `run_stats.json`.

| # | Etapa | Módulo | Qué hace |
|---|---|---|---|
| 0 | Inventario | `ingest/index.py` | Clasifica archivos por extensión, detecta ausencias, `paper_id` estable |
| 1 | PDF | `ingest/pdf.py` | PyMuPDF (pdfplumber de respaldo): chunks `p{página}:s{sección}:c{n}`, diagnóstico por página, headings, OCR por visión si el documento es escaneado |
| 2 | Tablas/figuras | `ingest/tables.py` | Captions (`Table N`/`Figure N`) y rejillas pdfplumber → chunks citables |
| 3 | Suplementos/datos | `ingest/supplements.py` | Adaptadores por extensión → chunks `sheet`/`supplement` + perfil por archivo |
| 4 | Código | `ingest/code.py` | `.py/.R/.ipynb/...` → chunks por líneas; **nunca se ejecuta** |
| 5 | Claims | `claims.py` | LLM (`prompts/claims.md`, rol fast) o extractor determinista; citas re-verificadas por código |
| 6 | Juez | `retrieve.py` + `judge.py` | BM25 + boosts (números, refs a figura/tabla) → juez LLM (rol strong) en paralelo; salida re-verificada |
| 7 | Citas | `verify_citations.py` | `chunk_id` debe existir y la quote aparecer en el chunk (normalizado); ubicación derivada por código |
| 8 | Numérico | `checks/numeric.py` | 8 checks internos genéricos con fórmula y tolerancia en `detail` |
| 9 | Coherencia | `checks/consistency.py` | Mismo valor entre secciones; ambiguo → `cannot_run`, nunca acusación |
| 10 | Gaps | `gaps.py` | LLM (strong) con citas re-verificadas + fallback determinista; calibración de confianza |
| 11 | Dossier | `dossier.py`, `schema.py` | JSON/Markdown validados por pydantic; recomendación y resumen alineados |

Módulos legados/configurables (no integrados al pipeline principal):
`numeric_verification.py` (checks CSV guiados por `numeric_checks.json`),
`numeric_audit.py` y la CLI `stage2_verifier.py`.

## 2. Contratos (`schema.py`)

- `Chunk`: unidad citable (`id, paper_id, kind, text, page, section, label,
  file, line_start/end, bbox, meta`). Kinds: `text|table|figure|supplement|
  code|sheet|readme`.
- `Citation`: `chunk_id + quote` (+ `location` derivada). Sin cita verificada
  no hay veredicto positivo: `verify_claim` degrada a `Cannot be assessed`.
- `Claim`: `statement, section, claim_type (result|background|method|
  unknown), claim_kind, reported_values`, `values[]` tipados
  (`role,value,unit,context,comparator`), `citations, sub_findings, checks,
  reanalyzed(bool), verdict, rubric_label, evaluation, confidence`.
- Veredictos: `Supported|Partially supported|Not supported|Cannot be
  assessed` → rúbrica `Verified|Contradicted|Cannot be assessed` (un solo
  mapeo, `rubric_for`).
- `Check`: `name,status(passed|failed|cannot_run|not_applicable),detail,
  scope(ingestion|verification),citations,value,expected,tolerance`.

## 3. Matriz de capacidades (estado real verificado)

| Capacidad requerida | Estado | Evidencia / límite |
|---|---|---|
| PDF digital, multi-columna, secciones | ✅ | PyMuPDF por bloques+fuente tipográfica; vocabulario de headings en inglés |
| PDF escaneado / OCR | 🟡 | OCR por visión a nivel documento (`scanned` global); candidatos = todas las páginas hasta `OCR_MAX_PAGES` (los PDFs suplemento nunca pasan OCR); el respaldo pdfplumber **no** hace OCR; diagnóstico por página existe (`page_stats`) pero no se usa para OCR selectivo |
| Tablas y figuras | 🟡 | Captions y rejillas como chunks **sin vínculo** caption↔rejilla: el contador secuencial de `table_data{N}` puede coincidir accidentalmente con «Table N» al recuperar evidencia; figuras solo caption (sin lectura de imagen salvo OCR de página) |
| Suplementos CSV/TSV/XLSX/TXT/MD/DOCX/PDF | ✅ | Adaptadores con perfil por hoja |
| JSON | ✅ (esta etapa) | Lista de objetos → tabla; objeto → chunks con `keys`; inválido → `unreadable` con error |
| Parquet | 🟡 | Adaptador vía pandas; requiere pyarrow/fastparquet (opcional, no declarado); sin motor → `unreadable` explícito |
| RDA/RDS | 🟡 | Adaptador vía pyreadr opcional; sin instalar → limitación explícita, nunca «ausente» |
| Perfiles de datos | ✅ (esta etapa) | `column_names, dtypes, missing, missing_by_column` por hoja en `metadata.supplement_profiles` |
| Claim extraction | 🟡 | LLM: 6 tipos; determinista: sesgo estadístico/numérico y verbos en inglés; campos de población/variables/grupos **no** existen en el schema (solo `values[].context/unit`) |
| Evidencia contextual | 🟡 | BM25 ASCII + boost por números y refs; sin stemming ni tokens multilingües; el juez ve solo la primera línea (perfil) de los chunks `sheet`, no las filas; evidencia clasificada solo implícitamente |
| Verificación textual | ✅ | Juez LLM + reverificación de citas por código |
| Validación de datos | 🟡 | Checks internos sobre valores reportados; **no** recalcula desde datasets (perfiles sí; filas solo preview ≤500) |
| Reproducción | 🟡 | `reanalyzed` siempre `False`; nunca se afirma reproducción; sin campo explícito por nivel |
| Checks adaptativos por metodología | ❌ | No hay detección de metodología; se ejecutan los checks genéricos cuyos valores tipados existan (porcentaje/CI/p/Welch/rangos/significación/texto-vs-tabla). Sin regresión, correlación, supervivencia, series temporales, modelos predictivos ni cualitativo |
| Texto vs tabla | 🟡 | Exige contexto compartido, pero elige la celda **numéricamente más cercana** sin semántica fila/columna → riesgo de falso positivo |
| Incertidumbre | 🟡 | `cannot_run` + «definitions may differ»; sin taxonomía de causas (missing/ambiguous/unreadable/insufficient/failed-reproduction) |
| Gaps | 🟡 | Binario `documented_problem|missing_information`; sin categoría, sin `claim_ids`, deduplicación exacta (fallback) o del LLM |
| Recomendación editorial | 🟡 | LLM + calibración por código (sin reanálisis nunca `high`; `Accept` sin justificación → degrada); el fallback determinista puede recomendar por conteo de veredictos |
| Análisis de colección | ❌ | Solo single-paper; identificadores de datasets por regex de repositorios conocidos |
| Benchmarks/métricas | ❌ | Tests unitarios con mocks y PDFs sintéticos; sin harness de métricas (accuracy de citas/veredictos, falsos Verified/Contradicted, cobertura de parsing) ni corpus etiquetado cross-disciplina |

## 4. Debilidades generales (priorizadas)

1. **Niveles de verificación mezclados en un solo veredicto.** El juez evalúa
   apoyo textual; los checks numéricos son consistencia interna; no hay
   dimensiones separadas (textual / datos / reproducción) ni regla de
   combinación explícita y determinista más allá de degradar `Supported` ante
   un check `failed`.
2. **Sin adaptación por metodología.** Faltan detección de método y módulos
   extensibles; hoy todo paper pasa por el mismo menú numérico genérico.
3. **Asociación claim↔tabla frágil** («celda más cercana») y caption↔rejilla
   desvinculadas.
4. **Claims sin contexto estructurado** (población, variables, grupos de
   comparación): la recuperación y los checks dependen de texto libre.
5. **OCR no selectivo por página** y sin OCR en el lector de respaldo;
   documentos mixtos pueden duplicar páginas digitales.
6. **Gaps sin taxonomía ni vínculo a claims**; riesgo de duplicar el mismo
   hueco con wording distinto.
7. **Sin análisis de colección ni benchmarks** etiquetados.
8. **Tres motores numéricos, uno integrado**: `numeric_audit.py` y
   `numeric_verification.py`/`stage2_verifier.py` existen pero no corren en el
   pipeline principal, con vocabularios de estado incompatibles.
9. **Sesgos de idioma/layout**: heurísticas de headings, verbos y tokenización
   son en inglés; la palabra `"diabetes"` en el stopword set de coherencia es
   fuga de dominio (inofensiva aquí, incorrecta en principio).

Reglas que ya se cumplen en todo el sistema y no deben romperse: nunca
inventar citas/evidencia; apoyo textual ≠ validación empírica; no marcar
reproducido lo no ejecutado; número cercano ≠ correspondencia;
`Cannot be assessed` ante ausencia; problema documentado ≠ información
ausente; trazabilidad en cada hallazgo; no alterar veredictos sin
justificación explícita.

## 5. Plan de implementación (incremental, una etapa por vez)

- **Fase C — Ingesta universal** *(hecha en esta etapa)*: adaptadores JSON,
  Parquet (opcional) y RData (opcional); perfiles con columnas/dtypes/missing.
  Pendiente dentro de C: OCR selectivo por página en PDFs mixtos.
- **Fase D — Claims y evidencia contextual**: campos opcionales de contexto
  en `Claim` (variables, población/muestra, grupos, método declarado) sin
  forzarlos; tokenización multilingüe/stemming en recuperación; clases de
  evidencia (supporting/contradicting/contextual) separadas.
- **Fase E — Verificación multinivel y adaptativa**: campos por nivel
  (textual/datos/reproducción) con regla de combinación determinista;
  detección de metodología y registro de checks aplicables; primera
  re-verificación desde datos tabulares cuando haya fila/columna inequívoca.
- **Fase F — Incertidumbre, gaps y recomendación**: taxonomía de gaps con
  causa y `claim_ids`; deduplicación semántica simple; guardarraíles
  deterministas de recomendación (ausencias nunca implican por sí solas
  Major/Reject).
- **Fase G — Colección**: informe multi-paper que solo compare claims con
  población/variables/método comparables y datasets compartidos por
  identificador exacto.
- **Fase H — Benchmarks**: harness con fixtures sintéticos cross-disciplina
  y corpus local; métricas de citas, veredictos, falsos positivos/negativos,
  cobertura de parsing, tiempo y costo.

Cada fase termina con tests reales antes/después y con el pipeline completo
sin romper el flujo verificado de citas.
