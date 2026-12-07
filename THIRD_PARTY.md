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
| Python standard library | 3.10+ | PSF-2.0 | ZIP/XML docx parsing, JSON, regex, CLI. |

No model weights, datasets or third-party paper reviews are bundled. Phase 1
does not call any LLM provider and does not fetch external resources.

If the AGPL obligations of PyMuPDF are unacceptable for a future distribution,
remove the dependency and run on the MIT-licensed pdfplumber fallback already
implemented in `paper_auditor/ingest/pdf.py`.
