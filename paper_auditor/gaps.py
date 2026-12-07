"""Phase-1 reporting gaps: documented problems stay separate from missing information."""
from __future__ import annotations

from .schema import Check, CheckStatus, Gap, GapKind


def build_gaps(data_code_checks: list[Check], missing_items: list[str],
               limitations: list[str]) -> list[Gap]:
    """Only failed checks become documented problems; absences become missing information."""
    gaps: list[Gap] = []
    seen: set[str] = set()
    for check in data_code_checks:
        if check.status is not CheckStatus.failed:
            continue
        key = f"problem:{check.name}:{check.detail[:100]}"
        if key in seen:
            continue
        seen.add(key)
        gaps.append(Gap(kind=GapKind.documented, text=f"{check.name}: {check.detail}",
                        citations=check.citations[:3]))
    for item in missing_items + limitations:
        key = f"missing:{item[:100]}"
        if key in seen:
            continue
        seen.add(key)
        gaps.append(Gap(kind=GapKind.missing, text=item))
    return gaps


def questions_for_authors(gaps: list[Gap]) -> list[str]:
    questions: list[str] = []
    seen: set[str] = set()
    for gap in gaps:
        if gap.kind is GapKind.missing:
            text = f"Could the authors provide or clarify the missing item: {gap.text.rstrip('.')}?"
        else:
            text = ("Could the authors clarify the reported inconsistency: "
                    f"{gap.text.rstrip('.')}?")
        key = text.lower()[:120]
        if key not in seen:
            seen.add(key)
            questions.append(text[:500])
    return questions[:12]
