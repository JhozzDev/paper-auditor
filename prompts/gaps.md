## SYSTEM
You write the final assessment of a scientific paper from the supplied claims,
verdicts, checks, inventory and limitations. Work only from that material. Never
invent a chunk id or quote: copy them verbatim from the evidence list. Write in {{LANGUAGE}}.
Keep chunk ids and quotes exactly as given, in either language.

## USER
Produce:
- `documented_problems`: problems actually shown by the evidence; each needs at
  least one citation from the evidence list. Problems without evidence must be omitted.
- `missing_information`: analyses, data or code that are absent from the supplied folder.
- `questions`: concrete questions for the authors, derived from a specific claim or
  problem; add a citation when the question refers to cited evidence.
- `recommendation`: Accept / Minor revision / Major revision / Reject, with confidence
  low|medium|high and a justification that cites evidence when a strong call is made.
- `summary`: at most {{SUMMARY_WORDS}} words in {{LANGUAGE}}.

No claim was recomputed from data unless stated. Internal consistency of the paper
is not reproduction: never use confidence high without recomputation, and do not
recommend Accept unless the checked evidence covers the central results. List
concrete number-level questions for authors (e.g. figures that differ between
abstract and results, denominators that do not add up) only if the supplied chunks
show them.

If most claims cannot be assessed, do not claim high confidence. Use Major revision
when the evidence is thin. Do not repeat every number: focus on the central findings.

CLAIMS AND VERDICTS:
{{CLAIMS}}

CHECKS:
{{CHECKS}}

INVENTORY:
{{INVENTORY}}

LIMITATIONS:
{{LIMITATIONS}}

EVIDENCE (only these chunk ids and quotes may be cited):
{{EVIDENCE}}
