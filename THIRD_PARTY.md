# Third-party components

paper-auditor is MIT-licensed. The dependencies below keep their own licenses;
the MIT license of this repository does not relicense them. All are OSI-approved
and permit commercial use, subject to their own terms.

| Component | Version pin | License | Use in this project |
|---|---|---|---|
| [PyMuPDF](https://pymupdf.readthedocs.io/) | `>=2.0` | **AGPL-3.0** (dual-licensed with a commercial option) | Primary PDF text extraction. AGPL permits commercial use, but distribution of a modified network service may trigger source-disclosure obligations. A commercial license is available from Artifex. |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | `>=0.11` | MIT | Fallback PDF reader and table extraction. |
| [pydantic](https://docs.pydantic.dev/) | `>=2.8` | MIT | Schema validation for every artifact. |
| [pandas](https://pandas.pydata.org/) | `>=2.2` | BSD-3-Clause | CSV/TSV/XLSX profiling and previews. |
| [openpyxl](https://openpyxl.readthedocs.io/) | `>=3.1` | MIT | `.xlsx` reading via pandas. |
| [pytest](https://pytest.org/) | `>=8.0` | MIT | Test runner. |
| [google-genai](https://github.com/googleapis/python-genai) | `>=1,<3` | Apache-2.0 | Official Gemini SDK, imported only for `PROVIDER=gemini`. |
| [openai](https://github.com/openai/openai-python) | `>=1` | Apache-2.0 | Official OpenAI SDK, imported only for `PROVIDER=openai`. |
| [rank-bm25](https://github.com/dorianbrown/rank_bm25) | `>=0.2` | Apache-2.0 | Local BM25 ranking of evidence chunks per claim. |
| Python standard library | 3.10+ | PSF-2.0 | ZIP/XML docx parsing, JSON, regex, CLI. |

No model weights, datasets or third-party paper reviews are bundled. Ingestion
does not fetch external resources. The optional LLM judge (`PROVIDER=gemini|openai`)
imports only the selected provider's official SDK, and only when its key and both
model ids are in the environment; it uses no model tools or web search.

If the AGPL obligations of PyMuPDF are unacceptable for a future distribution,
remove the dependency and run on the MIT-licensed pdfplumber fallback already
implemented in `paper_auditor/ingest/pdf.py`.
