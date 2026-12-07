# paper-auditor — Phase 1 (deterministic ingestion)

`paper-auditor` is an agent intended to **reproduce** scientific papers rather than
summarise them: read a paper folder, rebuild each claim with code, compare the
result with what the authors reported, and mark every claim `Supported`,
`Partially supported`, `Not supported` or `Cannot be assessed`, with a citation
that points to an exact chunk of the paper.

**This repository currently implements Phase 1 only.** There is no LLM call, no
web search and no external fetch. Phase 1 turns an arbitrary paper folder into a
structured, schema-valid dossier and records what could and could not be read.
Claims are complete sentences copied from the text, each with a verified citation
and a section, but their verdicts are deliberately left as `Cannot be assessed`
with `evaluation: Not evaluated`. Phase 2 (LLM judging, reanalysis, sandbox
execution) is not wired.

## Install

```bash
python -m pip install -r requirements.txt
# or
make setup
```

Python 3.10+ is required. Tested on Windows/Python 3.12.

## Run one paper

```bash
python review.py path/to/paper_folder --out outputs --lang en
```

The folder format is:

```text
<paper_folder>/
  paper.pdf
  README.md
  data/           # optional
  supplements/    # optional
```

The command always writes:

```text
outputs/<paper_id>/dossier.md
outputs/<paper_id>/dossier.json
```

`paper_id` is the slugified folder name. If the folder is missing, unreadable or
has no PDF, the pipeline still writes a valid degraded dossier; it never aborts
the review because one stage failed.

Run the tests with:

```bash
python -m pytest -q
# or
make test
```

## Environment variables and models

Phase 1 needs no secrets and calls no model. `.env.example` contains empty
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY` slots reserved for
Phase 2; they are **not read** by this code.

Optional deterministic settings:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_CLAIMS` | `8` | maximum number of claims extracted |
| `MAX_PAGES` | unset | cap pages read from the main PDF (supplements are not capped) |

Model names, providers, token counts and costs are intentionally absent: none
were used. Do not invent numbers for the README's run-details section.

## Pipeline

0. **Inventory** (`ingest/index.py`): walks the folder, classifies files, detects
   missing `paper.pdf`, `README.md`, `data/`, `supplements/` and code, and assigns
   a stable `paper_id` from the folder name.
1. **PDF ingest** (`ingest/pdf.py`): PyMuPDF text blocks become paragraph chunks
   with `id`, `paper_id`, `kind`, `text`, `page`, `section`, `label`, `file` and
   `bbox`. The title is the largest long type on page 1. Section headings are
   detected from vocabulary, capitalisation, font size, run-in headings
   (`Discussion. The data...`) and reference lists; each claim keeps the section it
   came from. Chunk IDs are stable: `paper:p<page>:s<section-slug>:c<n>`. A PDF
   with almost no extractable text is flagged as scanned; no text is fabricated.
   pdfplumber is a fallback if PyMuPDF is unavailable.
2. **Tables and figures** (`ingest/tables.py`): `Table N` / `Figure N` captions
   become chunks with stable IDs `table{N}` / `fig{N}`; pdfplumber-extracted grid
   tables become `table_data{N}` chunks.
3. **Supplements and data** (`ingest/supplements.py`): every file in the folder
   inventory is considered, wherever it lives. CSV/TSV/XLSX are loaded with pandas
   and profiled (columns, dtypes, missing cells, row counts) with bounded previews;
   `.docx` is parsed from its XML zip; PDFs reuse the PDF reader; text files are
   chunked by line range. Each workbook sheet gets its own IDs
   (`paper:sheet:<path>:<Sheet>!A2:Z11` for data previews,
   `paper:file:<path>:profile:<Sheet>` for the profile), empty sheets included.
   Workbooks over 20 MB are inventoried sheet by sheet without loading all rows.
   Every file ends as `ingested`, `profiled` or `unreadable` with a reason (`.rda`,
   `.xls` without `xlrd`, archives, images), so a missing reader is never reported
   as missing data.
4. **Code** (`ingest/code.py`): `.py`, `.R`, `.ipynb`, `.sh` files are chunked by
   `file:L<a>-<b>` windows. Phase 1 never executes them.
5. **Claims** (`claims.py`): deterministic extraction of complete sentences,
   ranked by statistical and numeric content. Fragments, caption chunks, table
   rows and near-duplicates (token Jaccard, plus numeric fingerprint) are rejected
   and counted. Each claim keeps the original sentence as both statement and
   quote, its section, its reported values and an `evaluation` status. Phase 1
   leaves every claim `Not evaluated` with the verdict `Cannot be assessed`; no
   LLM is called.
6. **Verification** (`verify_citations.py`): any citation must name an existing
   chunk ID and its quote must occur in that chunk after normalising case,
   whitespace, unicode quotes and dash variants. Invalid citations are deleted;
   a verdict left without a citation is downgraded to `Cannot be assessed`.
   Locations are derived by code from the chunk (`p. X, section Y, Table Z` or
   `file:L<a>-<b>`), never written by a model.
7. **Dossier** (`dossier.py`): assembles the JSON, validates it with pydantic,
   and renders the seven required Markdown sections. The summary is generated by
   code and limited to 150 words by validation.

No stage may abort the run: each is wrapped, failures are recorded in
`metadata.stage_errors` and in the limitations under "Data and code check", and
the dossier is still written.

## Anti-fake-citation mechanism

- The only legal citation key is a `chunk_id` that exists in the ingested index.
- The quote is checked against the cited chunk text by code, with exact or
  whitespace/case/dash-normalised matching; fabricated quotes are rejected.
- The readable location is computed from the chunk's page/section/file/line
  fields, so a model can never invent "page 7, Table 3".
- If a non-`Cannot be assessed` verdict has no surviving citation, it is
  downgraded. `tests/test_verify_citations.py` asserts that an invented chunk ID
  and an invented quote are both rejected.

## Label mapping

The dossier verdict and the competition rubric label are distinct:

| Dossier verdict | `rubric_label` |
|---|---|
| `Supported` | `Verified` |
| `Not supported` | `Contradicted` |
| `Cannot be assessed` | `Cannot be assessed` |
| `Partially supported` | `Contradicted` if any sub-part was contradicted with evidence; otherwise `Cannot be assessed` |

Judgement rule: missing or ambiguous evidence defaults to `Cannot be assessed`.
There is no `Verified` without a verified citation and a check/reanalysis.

## Dossier sections

`outputs/<paper_id>/dossier.md` and `.json` contain exactly:

1. `Summary` (≤150 words, code-validated)
2. `Main claims` (numbered)
3. `Evidence check` (per claim: verdict, `rubric_label`, citations, checks)
4. `Data and code check` (`passed` / `failed` / `cannot_run` / `not_applicable` +
   reason)
5. `Reporting gaps` (`Documented problems` | `Missing information`)
6. `Questions for the authors`
7. `Recommendation` (`Accept` / `Minor revision` / `Major revision` / `Reject`,
   confidence `low|medium|high`, cited justification when available)

In Phase 1 the recommendation is conservative by construction: claims have no
verified evidence, so the default is `Major revision` with `low` confidence.

## How to run it on the five development papers

Put each paper in its own folder, e.g. `papers/01_Meigs_2008_Type_2_Diabetes/`,
with `paper.pdf`, `README.md`, and optional `data/` and `supplements/`. The
development folders are not distributed with this repository. Then:

```bash
# one at a time
python review.py papers/01_Meigs_2008_Type_2_Diabetes --out outputs --lang en
python review.py papers/02_Cohen_2018_CancerSEEK --out outputs --lang en
python review.py papers/03_Strittmatter_1993_APOE_Alzheimers --out outputs --lang en
python review.py papers/04_Parsons_2008_Glioblastoma --out outputs --lang en
python review.py papers/05_Mathys_2019_Alzheimers_Single_Cell --out outputs --lang en
```

or in one loop (PowerShell):

```powershell
Get-ChildItem papers -Directory | ForEach-Object {
  python review.py $_.FullName --out outputs --lang en
}
```

Measure wall time with `Measure-Command { python review.py ... }`. Phase 1 has
**zero model/token cost**; do not report a dollar cost that was not incurred.
The value of a real run is the dossier content, `metadata.chunk_count`,
`metadata.stage_errors`, the scanned-PDF flags, and the missing-material list.
A collection-level summary CLI is Phase 2 work and is not included.

## Documented failure

**Paper:** Meigs 2008, *Genotype Score in Addition to Common Risk Factors for
Prediction of Type 2 Diabetes* (NEJM). **Stage:** claim extraction.

The first implementation split sentences with a plain `(?<=[.!?])\s+` pattern.
Claim C2 therefore ended mid-citation at:

```text
... the cumulative incidence of diabetes increased significantly with increasing
score (P<0.001) (Fig.
```

`Fig.` was treated as a sentence boundary. The quote was still a literal substring
of the chunk, so citation verification accepted it: the dossier was schema-valid,
but the claim was not the authors' complete sentence.

Fix: one shared splitter (`paper_auditor/text.py`) that keeps `Fig.`, `et al.`,
initials (`J. B. Meigs`), `www.` and decimals inside the sentence, used by both PDF
chunking and claim extraction. C2 is now the full sentence from chunk
`01-meigs-2008-type-2-diabetes:p5:sresults:c1`, ending at
`... available with the full text of this article at www.nejm.org).`

Evidence after the fix: all 40 claims from the five papers end in `.`, `?` or `!`,
none starts mid-sentence, and every quote still verifies against its chunk.

## Run details

Measured on 2026-12-07 with Python 3.12, PyMuPDF 2.2 and pandas 2.2.3 on Windows.
Phase 1 uses no provider, model, token, network request or external dataset:
**cost 0 USD**, and wall time is the only runtime metric.

| Paper | Pages | Chunks | Text | Claims | Data files | Section coverage | Wall time |
|---|---|---|---|---|---|---|---|
| Meigs 2008 | 12 | 136 | 117 | 8 | 3 | 0.949 | 5.1 s |
| Cohen 2018 | 7 | 122 | 57 | 8 | 1 | 0.719 | 8.9 s |
| Strittmatter 1993 | 5 | 60 | 46 | 8 | 2 | 0.891 | 5.6 s |
| Parsons 2008 | 13 | 87 | 58 | 8 | 9 | 0.845 | 6.1 s |
| Mathys 2019 | 24 | 383 | 184 | 8 | 11 | 0.967 | 306.7 s |
| **Total** | **61** | **788** | **462** | **40** | **26** | — | **332.3 s** |

`Data files` counts every file found by the inventory, including unreadable ones.
`Section coverage` is `metadata.section_coverage`: the share of text chunks with a
non-front-matter label, so PDFs without headings (Cohen) use the `Body` fallback
and inflate it. Mathys dominates the runtime because a 22 MB workbook is profiled
sheet by sheet; wall time varies with disk cache (161–307 s across runs).
`metadata.stage_errors` is 0 for all five runs. Data checks: 3 `passed`, 2
`cannot_run` (Parsons `.rda`, Mathys `.xls`); an unparsed file is reported as a
limitation, not as a failed check or as an author gap.

## Credits

See [`THIRD_PARTY.md`](THIRD_PARTY.md). PyMuPDF is AGPL-3.0 (commercial license
available from Artifex); the MIT fallback reader is pdfplumber. This repository is
MIT-licensed. No paper data, peer reviews or third-party evaluations are bundled.

## Known limitations (Phase 1)

- No claim is judged; all verdicts are `Cannot be assessed` with
  `evaluation: Not evaluated` by design.
- No code execution, no recomputation and no external dataset access.
- No OCR: scanned PDFs are flagged, not read.
- Section detection is heuristic. PDFs without headings (the Cohen 2018 PDF) fall
  back to `Front matter`/`Body`; two-column layouts can merge paragraphs.
- Table extraction is shallow: captions and bounded grids become chunks, but a PDF
  table is not linked to its CSV/XLSX and numbers are not compared.
- Binary supplements are reported, not parsed: `.rda`, `.rds`, `.parquet`, `.dta`,
  `.sav`; `.xls` needs `xlrd`; archives are not expanded.
- Only inline previews of large tabular files are stored as chunks; the profile
  reports the true row count.
- The chunk index is hashed into `metadata.index_sha1` but not persisted, so quotes
  can only be re-checked by re-running the pipeline.
- `--lang es` localises the summary and the Phase-1 note only; gaps, questions and
  claim notes remain English.
- No collection summary and no cross-paper conflict detection yet.
- Do not feed the tool PII or confidential data; it is not designed or validated
  for that.
