# paper-auditor

**Revisiona papers científicos automáticamente.** Lee un paper, extrae sus afirmaciones (claims) y verifica cada una contra la evidencia del paper, datos suplementarios y código. Produce un dossier con un veredicto por afirmación.

**Regla fundamental:** NUNCA se inventa evidencia. Si el texto no está en el paper, el veredicto es `Cannot be assessed`, no `Verified`.

---

## Quick start

```bash
git clone <tu-repo>
cd paper-auditor
pip install -r requirements.txt
python review.py papers/01_Meigs_2008_Type_2_Diabetes --out out --no-llm
```

---

## Comandos

| Comando | Qué hace |
|---|---|
| `python review.py <carpeta> --out <out> --no-llm` | Revisa un paper sin APIs, $0 costo, totalmente determinista |
| `python review.py <carpeta> --out <out>` | Con LLM (necesita tu clave API gratuita) |
| `python review.py --collection <out>` | Resumen general de todos los papers: datasets compartidos, métodos repetidos, gaps comunes |
| `python -m pytest -q` | Corre 135 pruebas (todos los subsistemas) |

---

## Estructura de la carpeta del paper

```
<carpeta>/
  paper.pdf        # obligatorio
  data/            # opcional (tablas, datasets)
  supplements/     # opcional (XLSX, CSV, JSON, etc.)
```

El nombre de la carpeta es el `paper_id`. La salida va a `out/<nombre>/`.

Si falta la carpeta o no tiene PDF, el sistema escribe igualmente un dossier válido con la razón en `limitations`.

---

## Qué obtienes por paper

3 archivos en `out/<paper_id>/`:

- `dossier.md` — Revisión legible con resumen, claims, veredictos y gaps
- `dossier.json` — Mismo contenido, estructura JSON
- `run_stats.json` — Cuántas llamadas LLM, tokens, costo real

---

## Costos

| Modo | Costo por paper |
|---|---|
| `--no-llm` | **$0** (0 llamadas, determinista) |
| LLM free tier | `0.000000 (free tier)` mientras haya quota |

Precios en `pricing.json`: Tarifas oficiales AI Studio. Free tier activado por defecto. No hay costos ocultos.

---

## Tiempos de ejecución (benchmark `--no-llm`)

| Paper | Páginas | Chunks | Tiempo promedio |
|---|---|---|---|
| Meigs 2008 | 12 | 133 | 3.9 s |
| Cohen 2018 | 7 | 145 | 7.0 s |
| Strittmatter 1993 | 5 | 52 | 6.8 s |
| Parsons 2008 | 13 | 88 | 1.3 s |
| Mathys 2019 | 24 | 361 | 93.5 s |

**Benchmark total (5 papers):** ~112 s acumulado.

*Tiempos medidos en máquina Windows Python 3.12, modo `--no-llm`, sin tracemalloc. Mathys domina el runtime por tablas pdfplumber (~92 s) y suplementos XLSX (~34 s).*

---

## Fallo documentado (requerido por la convocatoria)

**Paper:** Meigs 2008. **Etapa:** extracción de claims.

El primer sistema dividía las frases automáticamente y un claim terminó a mitad de una cita:

```text
... the cumulative incidence of diabetes increased significantly with increasing
score (P<0.001) (Fig.
```

`Fig.` se trató como el final de la frase. La verificación aceptó la cita porque era substring literal, pero el claim no era la frase completa del paper.

**Solución:** Un único splitter que mantiene `Fig.`, `et al.`, iniciales y decimales dentro de la frase. Ahora el claim termina con el texto completo.

**Lección:** El matching de texto es necesario pero basta. Fragmentar claims puede crear trozos donde el match parece correcto pero se pierde el contexto.

---

## Estado de las pruebas

```
python -m pytest -q
135 passed in 4.49s
```

Todas las phases (2-7) pasaron. Sin fallos pendientes.

---

## Árbol del repositorio (lo necesario)

```
review.py              # Punto de entrada
paper_auditor/         # Código fuente (7 phases lógicas)
tests/                 # 135 tests
benchmark.py           # Cronometrador de tiempos
pricing.json           # Tarifas oficiales (editable)
```

---

## Para jueces

**Un comando basta:**

```bash
git clone <repo>
python review.py papers/01_Meigs_2008_Type_2_Diabetes --out out --no-llm
```

**Revisa:**

- `out/01-meigs-2008-type-2-diabetes/dossier.md` — Todas las citaciones son substrings literales
- `out/.../run_stats.json` — Costos y llamadas reales
- `python -m pytest -q` → 135 passed

**Pregunta clave:** Todo claim `Verified` tiene el texto exacto en el paper. Todo claim `Cannot be assessed` falta evidencia. No se inventan citaciones.

---

## Run details

| Item | Value |
|---|---|
| Modelos | `MODEL_FAST=gemini-3.5-flash-lite`, `MODEL_STRONG=gemini-3.5-flash` |
| Proveedor | Google AI Studio (clave en entorno, nunca hardcodeada) |
| Tiempo por paper (`--no-llm`) | Meigs 3.9s, Cohen 7.0s, Strittmatter 6.8s, Parsons 1.3s, Mathys 93.5s |
| Costo por paper | `$0` modo determinista; `0.000000 (free tier)` con LLM y quota disponible |
| Tiempo de colección (5 papers) | ~112s acumulado (`benchmark.py`) |
| Tests | `python -m pytest -q` → 135 passed |
| Sin costos ocultos | `pricing.json` oficial, free tier por defecto |

---

**paper-auditor** — Revisando ciencia con código, sin suposiciones.  
Determinista · Trazable · $0 costo (modo `--no-llm`)