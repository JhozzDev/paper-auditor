# paper-auditor — Fase 2 (auditoría reproducible)

`paper-auditor` no es un resumidor: toma una carpeta con un paper y construye un
**dossier** en el que cada afirmación principal lleva una cita verificable, un
veredicto y una recomendación. El objetivo es **reproducir** lo que el paper
afirma, no repetirlo. Los veredictos posibles son `Supported`,
`Partially supported`, `Not supported` y `Cannot be assessed`.

La ingesta es determinista. El juez LLM es opcional: solo se activa si están en
el entorno la clave del proveedor activo y los dos identificadores de modelo. Sin
ellos no hay llamadas de red y el dossier se degrada a Fase 1 con el motivo en
`limitations`. Ningún fallo de etapa aborta la revisión.

## Instalación

```bash
python -m pip install -r requirements.txt
# o
make setup
```

Requiere Python 3.10+. Probado en Windows con Python 3.12.

## Ejecución

```bash
python review.py ruta/a/la/carpeta --out outputs --lang en
# --no-llm       fuerza el modo degradado de Fase 1 aunque haya clave configurada
# --claims-only  usa el LLM para extraer claims pero omite el juez de veredictos
```

Formato de la carpeta:

```text
<paper_folder>/
  paper.pdf
  README.md
  data/           # opcional
  supplements/    # opcional
```

`paper_id` es el slug del nombre de la carpeta. La salida siempre es:

```text
outputs/<paper_id>/dossier.json
outputs/<paper_id>/dossier.md
outputs/<paper_id>/run_stats.json
```

Si la carpeta no existe, no se puede leer o no tiene PDF, el pipeline igual
escribe un dossier válido y degradado. Las pruebas:

```bash
python -m pytest -v
# o
make test
```

## Variables de entorno, modelos y costo

Las claves **solo** se leen de variables de entorno; no hay `.env` con valores
reales versionado y los modelos no están hardcodeados. Se importa únicamente el
SDK del proveedor activo (`google-genai` u `openai`).

| Variable | Valor por defecto | Uso |
|---|---|---|
| `PROVIDER` | `gemini` | `gemini` u `openai` |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | sin valor | clave del proveedor activo |
| `MODEL_FAST` / `MODEL_STRONG` | sin valor | modelos para las llamadas `fast` y `strong` |
| `MAX_CONCURRENCY` | `2` | llamadas LLM en paralelo |
| `LLM_TIMEOUT_S` | `90` | timeout por llamada |
| `CONTEXT_TOKEN_BUDGET` | `6000` | máximo de tokens estimados por claim; recorta chunks largos |
| `CACHE_DIR` | `.cache/llm` | caché en disco por proveedor+modelo+system+user+schema |
| `RPM_LIMIT` / `TPM_LIMIT` / `RPD_LIMIT` | sin límite local | cópialos del panel de tu proveedor |
| `MAX_CLAIMS` | `8` | máximo de claims extraídos |
| `MAX_PAGES` | sin límite | tope de páginas del PDF principal |
| `NUMERIC_TIMEOUT_S` | `20` | límite de tiempo de la etapa numérica por paper |
| `OCR_ENABLED` | `true` | activa OCR por visión cuando el PDF esté escaneado |
| `OCR_MAX_PAGES` | `12` | máximo de páginas enviadas a OCR |
| `OCR_DPI` | `110` | resolución de renderizado antes del OCR |

Si falta la clave o cualquiera de los dos modelos, `review.py` indica el motivo y
produce el dossier degradado. No hay búsqueda web ni herramientas del modelo: el
modelo solo puede nombrar `chunk_id`s y quotes literales, verificadas después por
código. Cualquier error del proveedor es una limitación, nunca un review fallido.

Las llamadas usan un token bucket local para RPM/TPM y un contador diario para
RPD («daily quota reached» degrada el paper), hasta 4 intentos con backoff
exponencial y jitter ante 429/5xx/timeouts, un reintento de reparación JSON y
validación pydantic en cada respuesta. La caché hace que la misma entrada cueste
**cero** llamadas la segunda vez.

`run_stats.json` guarda por paper: número de llamadas, aciertos de caché,
reintentos, 429 recibidos, tokens de entrada/salida/caché, costo por llamada,
`cache_hit`, uso de contexto, `citations_rejected`, `raw_failures` y los
contadores `numeric_*` y `ocr_*`.

### Costo y `pricing.json`

`pricing.json` trae los precios oficiales de AI Studio para los modelos del
autor (`gemini-3.5-flash-lite`: $0.30/$0.03/$2.50 y `gemini-3.5-flash`:
$1.50/$0.15/$9.00 por 1M de tokens in/cached/out), con `free_tier: true`
porque la clave usada es de la cuota gratuita: el costo incurrido se reporta
como `0.000000 (free tier)` y `free_tier: yes`. Pon `free_tier: false` en un
modelo para ver el equivalente de pago con esos mismos precios. Un modelo
ausente de `pricing.json` sigue reportando `unknown`: la herramienta nunca
inventa un precio. Para estimar el equivalente de pago, copia la tarifa
oficial vigente del modelo exacto desde la página de precios de tu proveedor y
compárala con `tokens_in`, `tokens_cached` y `tokens_out` de `run_stats.json`.

## Estructura del repositorio

- `review.py`: orquestador; cada etapa está aislada con `try/except`.
- `paper_auditor/ingest/`: inventario, PDF (diagnóstico por página y OCR),
  tablas, suplementos y código.
- `paper_auditor/claims.py`, `retrieve.py`, `judge.py`, `gaps.py`: extracción de
  claims, BM25, juez LLM en paralelo y cierre narrativo.
- `paper_auditor/llm.py`: adaptadores oficiales de Gemini y OpenAI importados de
  forma diferida, `call_json` / `ocr_page`, limitador, caché, telemetría y costos.
- `paper_auditor/checks/numeric.py`, `checks/consistency.py`, `numeric_audit.py`,
  `numeric_verification.py`, `stage2_verifier.py`: verificación numérica y de
  coherencia entre documentos en código puro, más una CLI independiente
  (`python stage2_verifier.py --dossier ... --paper-dir ...`).
- `paper_auditor/dossier.py`, `schema.py`, `config.py`: contratos, renderer y
  configuración.
- `prompts/*.md`, `pricing.json`, `THIRD_PARTY.md`: prompts editables, precios y
  licencias de terceros.
- `tests/`: 88 pruebas, todas con mocks (sin API real).

## Proceso

0. **Inventario** (`ingest/index.py`): clasifica archivos, detecta lo que falta y
   asigna el `paper_id`.
1. **PDF** (`ingest/pdf.py`): bloques de texto PyMuPDF → chunks con `id`,
   `paper_id`, `kind`, `text`, `page`, `section`, `label`, `file` y `bbox`. Los IDs
   son estables: `paper:p<page>:s<section-slug>:c<n>`. Se registran caracteres,
   imágenes y estado escaneado por página. pdfplumber es el lector de respaldo.
2. **Tablas y figuras** (`ingest/tables.py`): captions y rejillas → chunks
   `table{N}`, `fig{N}` y `table_data{N}`.
3. **Suplementos y datos** (`ingest/supplements.py`): CSV/TSV/XLSX se perfilan con
   pandas (columnas, dtypes y missing por hoja); JSON (lista de objetos o
   objeto) se estructura; Parquet y RDA/RDS usan adaptadores opcionales
   (pyarrow/pyreadr) y sin instalarlos se reportan como no parseados con motivo;
   `.docx` se lee de su ZIP XML; los PDFs reusan el lector de PDF; cada
   hoja tiene su propio ID. Un archivo ilisible se marca `unreadable` con motivo,
   nunca como dato ausente.
4. **Código** (`ingest/code.py`): `.py`, `.R`, `.ipynb`, `.sh` → chunks
   `file:L<a>-<b>`. El código nunca se ejecuta.
5. **Claims** (`claims.py`): con LLM, `prompts/claims.md` + `call_json(role="fast")`
   devuelve 3–8 claims centrales con `reported_values` tipados; el código descarta
   `source_chunk_id`s inventados y quotes no literales. Sin LLM se usa el
   extractor determinista de Fase 1.
6. **Recuperación + juez** (`retrieve.py`, `judge.py`): BM25 sobre todos los chunks
   con boost por números e IDs de figura/tabla; siempre se incluye el chunk de
   origen. `call_json(role="strong")` en paralelo con `prompts/judge.md`; el código
   re-verifica citas, baja veredictos sin respaldo y limita la confianza.
7. **Verificación de citas** (`verify_citations.py`): el `chunk_id` debe existir y
   la quote debe aparecer en el chunk (normalizando caso, espacios, unicode y
   guiones). Las ubicaciones legibles se derivan por código.
8. **Auditoría numérica y coherencia** (`checks/numeric.py`,
   `checks/consistency.py`, `numeric_audit.py`, sin LLM): ocho comprobaciones
   numéricas y contraste del mismo valor entre abstract, resultados, discusión,
   tablas/captions y suplementos. Cada hallazgo lleva fórmula, números y quotes
   verificadas; los desacuerdos ambiguos son `cannot_run` con «definitions may
   differ», nunca una acusación a los autores.
9. **Gaps y recomendación** (`gaps.py`): una llamada `strong` con
   `prompts/gaps.md`; el código re-verifica citas, separa problemas documentados
   de información ausente y calibra la confianza.
10. **Dossier** (`dossier.py`): JSON validado con pydantic y Markdown con las
    secciones requeridas.

## Citas falsas: mecanismo de defensa

- La única clave de cita válida es un `chunk_id` presente en el índice ingestado.
- La quote se compara contra el texto del chunk por código; las inventadas se
  descartan.
- La ubicación («p. X, sección Y, Tabla Z») se calcula desde los campos del chunk;
  el modelo nunca la escribe.
- Si un veredicto positivo se queda sin citas válidas, baja a `Cannot be assessed`.

## Mapeo de etiquetas

| Veredicto del dossier | `rubric_label` |
|---|---|
| `Supported` | `Verified` |
| `Not supported` | `Contradicted` |
| `Cannot be assessed` | `Cannot be assessed` |
| `Partially supported` | `Contradicted` solo si hay una sub-parte contradicha con citas; si no, `Cannot be assessed` |

Regla: ante evidencia ausente o ambigua, `Cannot be assessed`. No existe
`Verified` sin cita verificada.

## Secciones del dossier

`dossier.md` / `dossier.json` contienen:

1. `Summary` (≤150 palabras, validado por código)
2. `Main claims`
3. `Evidence check` (veredicto, `rubric_label`, citas y checks por claim)
4. `Data and code check` (`passed` / `failed` / `cannot_run` / `not_applicable`)
5. **Verification and reproduction** (cada check numérico con fórmula, valores y
   resultado; `passed` significa «internamente consistente», no reproducido)
6. `Reporting gaps` (`Documented problems` | `Missing information`)
7. `Questions for the authors`
8. `Recommendation` (`Accept` / `Minor revision` / `Major revision` / `Reject`,
   confianza `low|medium|high` y justificación citada cuando aplica)

El resumen y el campo `recommendation` se generan desde la misma variable para
que no puedan contradecirse.

## Verificación numérica

Los checks son genéricos (no hay reglas específicas de un paper ni de un campo):

1. porcentaje vs conteo (`100*n/N`);
2. suma de partes vs total declarado;
3. estimación dentro del IC, con simetría logarítmica para OR/RR/HR;
4. IC vs valor p (`SE=(ln(hi)-ln(lo))/(2*1.96)`, `z=ln(est)/SE`, p con `math.erf`);
5. medias/desviaciones de dos grupos (t de Welch, aproximación normal);
6. coherencia texto vs tabla con el mismo contexto;
7. rangos válidos (p, porcentaje, AUC/C statistic, SD);
8. comparaciones declaradas («significantly» / «no significant»).

Además, `checks/consistency.py` busca el mismo valor en secciones distintas
(abstract, resultados, discusión, tablas/captions y suplementos) y solo compara
cuando hay solapamiento de contexto; un número coincidente es `passed` y uno
distinto es `failed` salvo que el texto diga «approximately», «adjusted» o
similar, en cuyo caso es `cannot_run`.

La tolerancia por redondeo es `0.5 * 10^-k` más el error propagado. Un check
`failed` con citas verificadas añade un `sub_finding` contradicho al claim y un
problema documentado en gaps. Si el juez había dado `Supported`, el veredicto baja
a `Partially supported` y la confianza a `low`. Un check `passed` **no** levanta el
tope de confianza `medium`.

## OCR de páginas escaneadas

Cuando `metadata.pdf.scanned` es verdadero (más del 50 % de las páginas escaneadas
o menos de 200 caracteres por página), el pipeline intenta OCR con el proveedor
activo: renderiza cada página a `OCR_DPI`, envía hasta `OCR_MAX_PAGES` páginas en
paralelo y convierte la transcripción en chunks normales con
`meta.section_source = "ocr"`. El caché por hash del PNG evita repetir llamadas.
Si no hay clave, modelo o el OCR falla, el dossier lo dice explícitamente en
`limitations` y **todos los claims quedan `Cannot be assessed` / `Not evaluated`**.

## Calibración de confianza

`Claim.reanalyzed` existe pero hoy siempre es `False`: no se recalcula nada desde
`data/`. Por código:

- sin recomputación, la confianza nunca es `high`;
- si todos los claims son `Supported` y ninguno se recalculó: confianza `medium`
  como máximo y `Accept` degrada a `Minor revision` salvo justificación citada;
- si más de la mitad de los claims no está evaluada o es `Cannot be assessed`:
  confianza `low`;
- `Accept` o `Reject` exigen al menos una cita verificada en la justificación.

La consistencia interna del paper **no es** reproducción.

## Cómo ejecutar los cinco papers de desarrollo

Cada paper va en su propia carpeta, por ejemplo
`papers/01_Meigs_2008_Type_2_Diabetes/`, con `paper.pdf`, `README.md` y opcionalmente
`data/` y `supplements/`. Esas carpetas no se distribuyen con el repositorio.

```bash
python review.py papers/01_Meigs_2008_Type_2_Diabetes --out outputs --lang en
python review.py papers/02_Cohen_2018_CancerSEEK --out outputs --lang en
python review.py papers/03_Strittmatter_1993_APOE_Alzheimers --out outputs --lang en
python review.py papers/04_Parsons_2008_Glioblastoma --out outputs --lang en
python review.py papers/05_Mathys_2019_Alzheimers_Single_Cell --out outputs --lang en
```

En PowerShell, en un bucle:

```powershell
Get-ChildItem papers -Directory | ForEach-Object {
  python review.py $_.FullName --out outputs --lang en
}
```

Mide el tiempo con `Measure-Command { python review.py ... }`. El costo real
aparece en `run_stats.json`; no informes un costo que no se haya incurrido.

## Fallo documentado

**Paper:** Meigs 2008, *Genotype Score in Addition to Common Risk Factors for
Prediction of Type 2 Diabetes* (NEJM). **Etapa:** extracción de claims.

La primera implementación dividía frases con `(?<=[.!?])\s+` y el claim C2
terminaba a mitad de una cita:

```text
... the cumulative incidence of diabetes increased significantly with increasing
score (P<0.001) (Fig.
```

`Fig.` se trató como final de frase. La quote seguía siendo subcadena literal del
chunk, así que la verificación la aceptó: el dossier era válido, pero la afirmación
no era la frase completa del paper.

Corrección: un único splitter compartido (`paper_auditor/text.py`) que mantiene
`Fig.`, `et al.`, iniciales (`J. B. Meigs`), `www.` y decimales dentro de la frase.
C2 termina ahora en `... available with the full text of this article at www.nejm.org).`

## Detalles de ejecución (mediciones históricas de Fase 1)

Medido el 2026-12-07 con Python 3.12, PyMuPDF 2.2 y pandas 2.2.3 en Windows.
**Estas cifras corresponden a Fase 1, sin LLM, sin red y sin costo de tokens**;
no son el costo de la Fase 2.

| Paper | Páginas | Chunks | Texto | Claims | Archivos de datos | Cobertura de sección | Tiempo |
|---|---|---|---|---|---|---|---|
| Meigs 2008 | 12 | 136 | 117 | 8 | 3 | 0.949 | 5.1 s |
| Cohen 2018 | 7 | 122 | 57 | 8 | 1 | 0.719 | 8.9 s |
| Strittmatter 1993 | 5 | 60 | 46 | 8 | 2 | 0.891 | 5.6 s |
| Parsons 2008 | 13 | 87 | 58 | 8 | 9 | 0.845 | 6.1 s |
| Mathys 2019 | 24 | 383 | 184 | 8 | 11 | 0.967 | 306.7 s |
| **Total** | **61** | **788** | **462** | **40** | **26** | — | **332.3 s** |

`Archivos de datos` cuenta todo lo que encontró el inventario, incluso archivos
ilegibles. Mathys domina el tiempo porque perfila un workbook de 22 MB hoja por
hoja; el tiempo varió entre 161 y 307 s según la caché de disco. En esas cinco
corridas `metadata.stage_errors` fue 0. Un archivo no parseado se reporta como
limitación, nunca como check fallido ni como problema de los autores.

## Errores y limitaciones documentadas

- Ningún fallo aborta el review: cada etapa registra errores en
  `metadata.stage_errors`, `limitations`, `raw_failures`, `status_429`,
  reintentos y fallback determinista.
- Sin clave/modelos no se juzga: veredictos `Cannot be assessed` y
  `evaluation: Not evaluated`. Con LLM se juzgan claims ya extraídos; nunca se
  recalculan resultados.
- No hay ejecución de código, recomputación desde `data/` ni acceso a datasets
  externos. `reanalyzed` siempre es `False`.
- La detección de secciones es heurística; PDFs sin encabezados (Cohen 2018) caen
  en `Front matter`/`Body` y las columnas pueden mezclar párrafos.
- La extracción de tablas es superficial: captions y rejillas acotadas; una tabla
  del PDF no se vincula automáticamente con su CSV/XLSX.
- Suplementos binarios sin motor opcional se inventarian, no se parsean:
  `.parquet` (pyarrow/fastparquet) y `.rda`/`.rds` (pyreadr) se reportan como
  no parseados con el motivo; `.dta`, `.sav` siguen sin parsear; `.xls`
  requiere `xlrd`; los archivos no se expanden.
- Solo se guardan vistas previas de archivos tabulares grandes; el perfil sí
  registra el número real de filas.
- `metadata.index_sha1` se calcula sobre los chunks en memoria; el índice no se
  persiste, así que las quotes se reverifican reejecutando el pipeline.
- `--lang es` localiza el resumen y las notas de fase; gaps, preguntas y notas de
  claim siguen en inglés.
- Desacuerdos numéricos con definiciones ambiguas → `cannot_run`
  («definitions may differ»), no `failed`.
- OCR: máximo 12 páginas por defecto, 110 DPI, consume la misma cuota; las
  páginas omitidas se registran en `ocr_omitted`.
- `pricing.json` vacío → costo `unknown`; nunca se estima un precio.
- No hay resumen entre papers ni detección de conflictos cruzados.
- No introduzcas PII ni datos confidenciales: la herramienta no está validada
  para eso.

## Créditos

Ver [`THIRD_PARTY.md`](THIRD_PARTY.md). PyMuPDF es AGPL-3.0 (hay licencia
comercial de Artifex); el lector alternativo bajo licencia MIT es pdfplumber.
Este repositorio es MIT. No se distribuyen papers, reseñas de pares ni
evaluaciones de terceros.
