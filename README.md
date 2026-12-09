## Cómo funciona

**Ingestión y PDF parsing:** El sistema lee el paper.pdf utilizando PyMuPDF y pdfplumber. Clasifica bloques de texto con metadatos: paper_id, kind, text, page, section, label, file y file. Se registran caracteres, imágenes y estado escaneado por página. pdfplumber es el lector de respaldo para tablas. OCR selectivo: solo páginas scanned (más del 50% de páginas sin texto o menos de 200 caracteres por página), usando modelo visión LLM. _column_order: clasificación de dos columnas.

**Extracción de claims:** Con LLM (`prompts/claims.md` + `call_json(role="fast")`) devuelve 3-8 claims centrales con `reported_values` tipados. El código descarta `source_chunk_id`s inventados y quotes no literales. Sin LLM se usa el extractor determinista de Fase 1.

**Verificación multinivel (`apply_verification()`):** Reglas deterministas en cascada:
- `Verificado` = apoyo textual literal **AND** datos verificables
- `Cannot be assessed` = evidencia insuficiente (nunca adivinamos)
- Confianza `high` solo con recomputación exitosa (`recompute.py`)

**Checks numéricos (`checks/`):** 8 verificaciones genéricas (no específicas de un paper):
1. porcentaje vs conteo (`100*n/N`);
2. suma de partes vs total declarado;
3. estimación dentro el IC, con simetría logarítmica para OR/RR/HR;
4. IC vs valor p (`SE=(ln(hi)-ln(lo))/(2*1.96)`, `z=ln(est)/SE`, p con `math.erf`);
5. medias/desviaciones de dos grupos (t de Welch, aproximación normal);
6. coherencia texto vs tabla con el mismo contexto;
7. rangos válidos (p, porcentaje, AUC/C statistic, SD);
8. comparaciones declaradas (`significantly` / `no significant`).

Además, `checks/consistency.py` busca el mismo valor en secciones distintas (abstract, resultados, discusión, tablas/captions y suplementos) y solo compara cuando hay solapamiento de contexto; un número coincidente es `passed` y uno distinto es `failed` salvo que el texto diga `aproximadamente`, `ajustado` o similar, en cuyo caso es `cannot_run`.

La tolerancia por redondeo es `0.5 * 10^-k` más el error propagado. Un check `failed` con citas verificadas agrega un `sub_finding` contradicho al claim y un problema documentado en gaps. Si el juez había dado `Supported`, el veredicto baja a `Partially supported` y la confianza a `low`. Un check `passed` **no** levanta el tope de confianza `medium`.

**Verificación de citas (`verify_citations.py`):** El `chunk_id` debe existir y la quote debe aparecer en el chunk (normalizando caso, espacios, unicode y guiones). Las ubicaciones legibles se derivan por código.

**Gaps y recomendación (`gaps.py`):** Una llamada `strong` con `prompts/gaps.md`; el código re-verifica citas, separa problemas documentados de información ausente y calibra la confianza. **Rulea**: ante evidencia ausente o ambigua, `Cannot be assessed`. No existe `Verified` sin cita verificada.

**Recommendation:** `Accept` / `Minor revision` / `Major revision` / `Reject`, confianza `low|medium|high` y justificación citada cuando aplica. El resumen y el campo `recommendation` se generan desde la misma variable para que no puedan contradecirse.

**Dossier (`dossier.py`):** JSON validado con pydantic y Markdown con las secciones requeridas:
1. `Summary` (≤150 palabras, validado por código)
2. `Main claims`
3. `Evidence check` (veredicto, `rubric_label`, citas y checks por claim)
4. `Data and code check` (`passed` / `failed` / `cannot_run` / `not_applicable`)
5. **Verification and reproduction** (cada check numérico con fórmula, valores y resultado; `passed` significa «internamente consistente», no reproducido)
6. `Reporting gaps` (`Documented problems` | `Missing información`)
7. `Questions for the authors`
8. **Recommendation** (`Accept` / `Minor revision` / `Major revision` / `Reject`, confianza `low|medium|high` y justificación citada cuando aplica)

El resumen y el campo `recommendation` se generan desde la misma variable para que no puedan contradicirse.