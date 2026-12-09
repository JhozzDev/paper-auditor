"""Collection-level summary over per-paper dossiers, evidence-first.

Shared datasets require an exact identifier match in at least two dossiers.
Conflicts require near-identical statements, opposite verdicts and comparable
claim kinds; they are reported as potential conflicts needing comparability
review, never as proven contradictions between papers.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .schema import Dossier

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def load_dossiers(root: str | Path) -> list[Dossier]:
    root = Path(root)
    paths = [root / "dossier.json"] if (root / "dossier.json").is_file() else \
        sorted(root.rglob("dossier.json"))
    dossiers = []
    for path in paths:
        try:
            dossiers.append(Dossier.model_validate(
                json.loads(path.read_text(encoding="utf-8"))))
        except Exception:
            continue  # an unreadable dossier is omitted, never invented
    return dossiers


def build_collection_report(dossiers: list[Dossier]) -> dict:
    by_identifier: dict[str, list[str]] = defaultdict(list)
    for dossier in dossiers:
        for identifier in dossier.identifiers:
            by_identifier[identifier].append(dossier.paper_id)
    shared = [{"identifier": identifier, "papers": sorted(set(papers))}
              for identifier, papers in sorted(by_identifier.items())
              if len(set(papers)) >= 2]

    conflicts = []
    method_counts: Counter = Counter()
    kind_by_paper: dict[str, Counter] = {}
    for dossier in dossiers:
        kinds = Counter(claim.claim_kind for claim in dossier.claims if claim.claim_kind)
        kind_by_paper[dossier.paper_id] = kinds
        method_counts.update(kinds.elements())
    for left_index, left in enumerate(dossiers):
        for right in dossiers[left_index + 1:]:
            for claim_a in left.claims:
                for claim_b in right.claims:
                    if claim_a.claim_kind and claim_b.claim_kind \
                            and claim_a.claim_kind != claim_b.claim_kind:
                        continue
                    verdicts = {claim_a.verdict.value, claim_b.verdict.value}
                    if verdicts != {"Supported", "Not supported"}:
                        continue
                    tokens_a, tokens_b = _tokens(claim_a.statement), _tokens(claim_b.statement)
                    if not tokens_a or not tokens_b:
                        continue
                    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
                    if jaccard < 0.7:
                        continue
                    conflicts.append({
                        "papers": [left.paper_id, right.paper_id],
                        "claims": [claim_a.id, claim_b.id],
                        "statement_similarity": round(jaccard, 3),
                        "verdicts": [claim_a.verdict.value, claim_b.verdict.value],
                        "citations": [[c.chunk_id for c in claim_a.citations],
                                      [c.chunk_id for c in claim_b.citations]],
                        "note": "Potential conflict: comparability of populations, "
                                "variables and methods must be confirmed before "
                                "treating this as a contradiction."})

    gap_categories: Counter = Counter()
    for dossier in dossiers:
        for gap in dossier.gaps:
            if gap.category:
                gap_categories[gap.category] += 1
    repeated = [{"kind": kind, "papers": sorted(
        pid for pid, kinds in kind_by_paper.items() if kinds.get(kind))}
        for kind, count in method_counts.items() if count >= 2]

    return {
        "papers": [{"paper_id": d.paper_id, "title": d.title,
                    "claims": len(d.claims),
                    "recommendation": d.recommendation.value,
                    "identifiers": d.identifiers} for d in dossiers],
        "shared_datasets": shared,
        "potentially_overlapping_samples": [
            {"identifier": item["identifier"], "papers": item["papers"],
             "note": "Same dataset identifier in both papers; sample overlap is "
                     "possible but not established by the identifier alone."}
            for item in shared],
        "conflicting_findings": conflicts,
        "repeated_methodologies": repeated,
        "common_limitations": [{"category": cat, "count": count}
                               for cat, count in gap_categories.most_common()
                               if count >= 2],
        "evidence_gaps": [{"category": cat, "count": count}
                          for cat, count in gap_categories.most_common()],
        "additional_analyses_required": _next_steps(dossiers, shared, conflicts),
    }


def _next_steps(dossiers, shared, conflicts) -> list[str]:
    steps = []
    if conflicts:
        steps.append("Confirm population, variable and method comparability for each "
                     "potential conflict before drawing cross-paper conclusions.")
    if shared:
        steps.append("Verify whether papers sharing a dataset identifier analysed "
                     "overlapping samples or disjoint subsets.")
    if any(gap.category == "missing_code" for d in dossiers for gap in d.gaps):
        steps.append("Request analysis code for papers in the collection that lack it; "
                     "absence alone does not invalidate their findings.")
    if any(claim.reproduction.value == "Not attempted" for d in dossiers for claim in d.claims):
        steps.append("Independent recomputation remains outstanding for the claims "
                     "listed as Not attempted in the per-paper dossiers.")
    return steps or ["No collection-level follow-up is required by the available evidence."]


def render_collection_markdown(report: dict) -> str:
    lines = ["# Collection summary", ""]
    lines += ["## Papers", ""]
    for paper in report["papers"]:
        lines.append(f"- `{paper['paper_id']}` — {paper['title']} "
                     f"({paper['claims']} claims, {paper['recommendation']})")
    lines += ["", "## Shared datasets (exact identifier match)", ""]
    lines += [f"- `{item['identifier']}`: {', '.join(item['papers'])}"
              for item in report["shared_datasets"]] or ["- None established."]
    lines += ["", "## Potentially overlapping samples", ""]
    lines += [f"- `{item['identifier']}`: {', '.join(item['papers'])} — {item['note']}"
              for item in report["potentially_overlapping_samples"]] or ["- None established."]
    lines += ["", "## Potential conflicting findings", ""]
    for item in report["conflicting_findings"]:
        lines.append(f"- {item['papers'][0]} {item['claims'][0]} ({item['verdicts'][0]}) vs "
                     f"{item['papers'][1]} {item['claims'][1]} ({item['verdicts'][1]}), "
                     f"similarity={item['statement_similarity']} — {item['note']}")
    if not report["conflicting_findings"]:
        lines.append("- None established.")
    lines += ["", "## Repeated methodologies / claim kinds", ""]
    lines += [f"- {item['kind']}: {', '.join(item['papers'])}"
              for item in report["repeated_methodologies"]] or ["- None established."]
    lines += ["", "## Common limitations and evidence gaps", ""]
    lines += [f"- {item['category']}: {item['count']}"
              for item in report["evidence_gaps"]] or ["- None recorded."]
    lines += ["", "## Additional analyses required", ""]
    lines += [f"- {step}" for step in report["additional_analyses_required"]]
    lines.append("")
    return "\n".join(lines)
