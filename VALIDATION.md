# Validación, rendimiento y reproducibilidad (Phase 7)

Mediciones reales en esta máquina (Windows, Python 3.12), modo `--no-llm`
(determinista, sin red ni costo). Reproducible con:

```bash
python benchmark.py papers --out benchmark-out   # 5 papers locales, modo determinista
python -m pytest -q                              # 134 tests
```

## A. Regresión

Suite completa: **134 passed** (escenarios exitosos, fallidos y ambiguos por
subsistema: PDF/OCR selectivo, tablas con vínculo caption↔rejilla, suplementos
CSV/XLSX/JSON/Parquet/RDA con dependencias ausentes y archivos corruptos,
claims/retrieval/citas, checks numéricos y de coherencia, recomputación,
ejecución de código opt-in, veredictos multinivel, gaps/recomendación y
colección). Sin fallos pendientes.

## B. Generalización (corpus local de 5 papers, todos biomédicos)

| Paper | Pág. | Chunks | Tiempo | Checks P/C | Cob. parsing | Citas acept. |
|---|---|---|---|---|---|---|
| Meigs 2008 | 12 | 133 | 3,9 s | 29/17 | 1,00 (3/3) | 1,00 |
| Cohen 2018 | 7 | 145 | 7,0 s | 23/11 | 1,00 (1/1) | 1,00 |
| Strittmatter 1993 | 5 | 52 | 6,8 s | 21/17 | 1,00 (2/2) | 1,00 |
| Parsons 2008 | 13 | 88 | 1,3 s | 21/21 | 0,89 (8/9, RDA sin pyreadr) | 1,00 |
| Mathys 2019 | 24 | 361 | 93,5 s | 13/16 | 0,82 (9 ing., 1 profiled >20 MB, 1 `.xls` sin xlrd) | 1,00 |

En modo `--no-llm` ningún claim puede ser `Verified` (sin juez no hay apoyo
textual evaluado): **false Verified = 0** y `Cannot be assessed` correcto en
los 40 claims por construcción del motor multinivel. La tasa de aceptación de
citas (quotes literales verificadas) fue 1,00 en los cinco. Reproducción
independiente: 0 intentos en este modo (los claims deterministas rara vez
aportan roles mean/SD/n con contexto); la capacidad está cubierta por tests
sintéticos con datasets controlados. **Límite honesto:** el corpus local es
biomédico; la generalización cross-disciplina se apoya en fixtures sintéticos
de los tests, no en papers etiquetados de otras áreas.

## C. Perfil por etapas (Mathys, el paper pesado, sin tracemalloc)

pdf 5,3 s · tablas 92,4 s · suplementos 32,1 s · claims 0,1 s · numérico 0,01 s ·
coherencia 0,6 s · recomputación 33,9 s. Cuellos identificados y optimizados:

1. **Tablas (pdfplumber re-parsea el PDF)**: las rejillas solo se extraen en
   páginas con caption de tabla al inicio de línea (+página siguiente), con
   fallback a referencias si no hay ninguna. Las captions vienen de PyMuPDF.
2. **Recomputación**: gate temprano — si ningún claim tiene roles mean/SD/n
   con contexto, no se releen datasets (antes se re-parseaban los XLSX).
3. **Retrieval**: caché de una entrada del corpus BM25 (el juez recupera por
   claim sobre el mismo corpus).

Resultado medido (mismos conteos de checks passed/cannot_run por paper):
Meigs 5,2→3,9 s · Parsons 5,7→1,3 s · Mathys ~165→93,5 s.
Nota metodológica: medir con `tracemalloc` infló Mathys a 935 s; el benchmark
ya no lo usa. Costo LLM en estas corridas: 0 llamadas (modo determinista);
con LLM, `run_stats.json` reporta llamadas/tokens y el costo según
`pricing.json` (`unknown` si está vacío, nunca inventado).

## D. Reproducibilidad verificada

Clon limpio (`git clone` a un directorio temporal): `pip install --dry-run -r
requirements.txt` resolvió con exit 0 y el código clonado ejecutó
`review.py papers/01_... --no-llm` produciendo dossier válido (exit 0,
`dossier.json` presente). Sin clave/modelos el pipeline degrada de forma
determinista con el motivo en `limitations`.

## Limitaciones restantes

- Suplementos XLSX grandes siguen dominando (~32 s en Mathys): pandas lee el
  libro completo aunque solo se conserven 500 filas.
- El benchmark es `--no-llm`: no mide latencia/costo de API reales por etapa.
- No hay corpus etiquetado cross-disciplina para precisión/recall de claims
  ni tasas reales de falso Verified/Contradicted con juez LLM.
- Varianza de tiempos entre corridas en esta máquina (p. ej. suite de tests
  entre 3,5 s y 23 s según carga); las cifras son de una corrida limpia.
