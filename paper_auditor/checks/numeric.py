"""Pure-code numeric consistency checks. No LLM, no network, no model-specific rules.

Every finding names the numbers and the formula used, and cites only chunk ids
and literal quotes re-verified by verify_citations. Ambiguous definitions become
`cannot_run` ("definitions may differ"), never an accusation of author error.
"""
from __future__ import annotations

import math
import re
import time

from ..schema import Check, CheckStatus, Chunk, Citation, Claim, ReportedValue
from ..verify_citations import verify_citations

MINUS = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", " ": "", "\xa0": ""})
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:[.,]\d+)?(?:[eE][-+]?\d+)?%?")
RATIO_RE = re.compile(r"\b(?:OR|RR|HR|odds ratio|risk ratio|hazard ratio)\b", re.IGNORECASE)
AMBIGUOUS_RE = re.compile(r"\b(?:approximately|about|roughly|adjusted|unadjusted|"
                          r"different population|subset|crude)\b", re.IGNORECASE)


def parse_number(raw) -> tuple[float, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw), 0
    text = str(raw).translate(MINUS).replace(" ", "").replace("%", "")
    text = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", text).replace(",", "")
    match = NUM_RE.search(text)
    if not match:
        return None
    token = match.group(0)
    decimals = len(token.split(".")[1].split("e")[0].split("E")[0]) if "." in token else 0
    try:
        return float(token), decimals
    except ValueError:
        return None


def _tol(decimals: int) -> float:
    return 0.5 * 10 ** (-decimals)


def _ci_z(text: str) -> tuple[float, int]:
    """z for the CI level actually stated in the paper (default 95% -> 1.96)."""
    match = re.search(r"(\d{2,3})\s*%\s*(?:confidence interval|\bCI\b)", text, re.IGNORECASE)
    level = int(match.group(1)) if match else 95
    return {90: 1.645, 95: 1.96, 99: 2.576}.get(level, 1.96), level


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0)))


def _two_sided_p(z: float) -> float:
    return 2.0 * (1.0 - _phi(z))


def _quotes(claim: Claim, by_id: dict) -> tuple[str, list[Citation]]:
    valid, _ = verify_citations(claim.citations, by_id)
    raw = " ".join(cite.quote for cite in valid)
    if not raw:
        raw = " ".join(by_id[cid].text[:1200] for cid in claim.source_chunk_ids if cid in by_id)
    return raw, valid


def _typed(claim: Claim, *roles: str):
    return [value for value in claim.values if not roles or value.role in roles]


def _make(name: str, claim: Claim, citations: list[Citation], status: CheckStatus,
          detail: str, value=None, expected=None, tolerance=None) -> Check:
    if not citations and status in {CheckStatus.passed, CheckStatus.failed}:
        status = CheckStatus.cannot_run
        detail += "; definitions may differ (no verified quote)"
    return Check(name=name, status=status, detail=detail, scope="verification",
                 citations=citations[:4], value=value, expected=expected, tolerance=tolerance)


def _judge(label: str, observed: float, expected: float, tol: float,
           ambiguous: bool) -> tuple[CheckStatus, str]:
    diff = abs(observed - expected)
    if diff <= tol:
        status = CheckStatus.passed
        note = "internally consistent"
    elif ambiguous:
        status = CheckStatus.cannot_run
        note = "definitions may differ; candidate for review, not an author error"
    else:
        status = CheckStatus.failed
        note = "inconsistent with the reported numbers"
    return status, (f"{label}: observed={observed:.6g}, expected={expected:.6g}, "
                    f"difference={diff:.6g}, tolerance={tol:.6g}; {note}")


def _is_ratio(claim: Claim, text: str) -> bool:
    return bool(RATIO_RE.search(text + " " + " ".join(
        f"{item.context} {item.unit}" for item in claim.values)))


def _percent_count(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    nums = _typed(claim, "n")
    pct = _typed(claim, "percent")
    count = total = None
    if len(nums) >= 2 and pct:
        count = nums[0].value
        total = nums[1].value
        percent = pct[0].value
    elif nums and pct:
        match = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s+of\s+(\d[\d,]*)", text, re.IGNORECASE)
        if match:
            percent, total = match.group(1), match.group(2)
            count = None
        else:
            match = re.search(r"(\d[\d,]*)\s*\(\s*(\d+(?:[.,]\d+)?)\s*%\s*\)\s*of\s+(\d[\d,]*)",
                              text, re.IGNORECASE)
            if match:
                count, percent, total = match.group(1), match.group(2), match.group(3)
            else:
                count, percent = None, None
    else:
        return []
    if not total:
        return [_make("percent_vs_count", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: denominator N was not reported")]
    parsed_count = parse_number(count) if count else None
    parsed_total = parse_number(total)
    parsed_pct = parse_number(percent)
    if not (parsed_total and parsed_pct) or parsed_total[0] == 0:
        return [_make("percent_vs_count", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: unparseable count or denominator")]
    denominator, dk = parsed_total
    reported, pk = parsed_pct
    if not parsed_count:
        return [_make("percent_vs_count", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: numerator n was not reported")]
    numerator, nk = parsed_count
    expected = 100.0 * numerator / denominator
    tol = _tol(pk) + (100.0 / denominator) * _tol(nk) + (100.0 * numerator / denominator**2) * _tol(dk)
    status, detail = _judge("formula x = 100*n/N", reported, expected, tol,
                            bool(AMBIGUOUS_RE.search(text)))
    detail = (f"numbers: n={numerator:g}, N={denominator:g}, x={reported:g}; "
              f"formula: x = 100*n/N; {detail}")
    return [_make("percent_vs_count", claim, cites, status, detail,
                  reported, expected, tol)]


def _sum_parts(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*\+\s*(\d+(?:[.,]\d+)?)\s*(?:=|is|equals)\s*"
                      r"(\d+(?:[.,]\d+)?)", text, re.IGNORECASE)
    if not match:
        return []
    parts = [parse_number(match.group(1)), parse_number(match.group(2))]
    total = parse_number(match.group(3))
    if not total or any(part is None for part in parts):
        return []
    expected = sum(part[0] for part in parts)
    tol = sum(_tol(part[1]) for part in parts) + _tol(total[1])
    status, detail = _judge("formula total = sum(parts)", total[0], expected, tol,
                            bool(AMBIGUOUS_RE.search(text)))
    detail = (f"numbers: parts=[{', '.join(f'{p[0]:g}' for p in parts)}], "
              f"declared_total={total[0]:g}; formula: total = sum(parts); {detail}")
    return [_make("sum_parts_vs_total", claim, cites, status, detail,
                  total[0], expected, tol)]


def _estimate_ci(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    est = next(iter(_typed(claim, "estimate", "mean")), None)
    low = next(iter(_typed(claim, "ci_low")), None)
    high = next(iter(_typed(claim, "ci_high")), None)
    if not (est and low and high):
        return []
    point = parse_number(est.value) if est else None
    lo = parse_number(low.value) if low else None
    hi = parse_number(high.value) if high else None
    if not (point and lo and hi):
        return []
    ratio = _is_ratio(claim, text)
    if ratio and (point[0] <= 0 or lo[0] <= 0 or hi[0] <= 0):
        return [_make("estimate_vs_ci", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: ratio bounds must be positive")]
    transform = math.log if ratio else (lambda x: x)
    centre = (transform(lo[0]) + transform(hi[0])) / 2.0
    observed = transform(point[0])
    tol = (_tol(point[1]) + _tol(lo[1]) + _tol(hi[1])) / 2.0
    inside = lo[0] <= point[0] <= hi[0]
    status, detail = _judge("formula centre=(f(lo)+f(hi))/2, f=log for ratios",
                            observed, centre, tol,
                            bool(AMBIGUOUS_RE.search(text)) or not inside)
    detail = (f"numbers: estimate={point[0]:g}, lo={lo[0]:g}, hi={hi[0]:g}; "
              f"formula: centre=(f(lo)+f(hi))/2 (f=log for ratios); {detail}")
    return [_make("estimate_vs_ci", claim, cites, status, detail,
                  observed, centre, tol)]


def _ci_p(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    est = next(iter(_typed(claim, "estimate", "mean")), None)
    low = next(iter(_typed(claim, "ci_low")), None)
    high = next(iter(_typed(claim, "ci_high")), None)
    pval = next(iter(_typed(claim, "p_value")), None)
    if not (est and low and high and pval):
        return []
    parsed = [parse_number(item.value) for item in (est, low, high, pval)]
    if any(item is None for item in parsed):
        return []
    point, lo, hi, reported = parsed
    ratio = _is_ratio(claim, text)
    if ratio and (point[0] <= 0 or lo[0] <= 0 or hi[0] <= 0):
        return [_make("ci_vs_p_value", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: ratio bounds must be positive")]
    z_level, ci_level = _ci_z(text + " " + claim.statement)
    if ratio:
        se = (math.log(hi[0]) - math.log(lo[0])) / (2.0 * z_level)
        z = math.log(point[0]) / se if se else 0.0
        formula = f"SE=(ln(hi)-ln(lo))/(2*{z_level:g}); z=ln(est)/SE; p=2*(1-Phi(|z|))"
    else:
        se = (hi[0] - lo[0]) / (2.0 * z_level)
        z = point[0] / se if se else 0.0
        formula = f"SE=(hi-lo)/(2*{z_level:g}); z=est/SE; p=2*(1-Phi(|z|))"
    if se <= 0:
        return [_make("ci_vs_p_value", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: non-positive standard error")]
    expected_p = _two_sided_p(abs(z))
    tol = _tol(reported[1]) + max(1e-4, 0.01 * expected_p)
    comparator = (pval.comparator or "").strip()
    if comparator in {"<", "<="}:
        ok = expected_p <= reported[0] + tol
    elif comparator == ">":
        ok = expected_p >= reported[0] - tol
    else:
        ok = abs(reported[0] - expected_p) <= tol
    status = CheckStatus.passed if ok else (
        CheckStatus.cannot_run if AMBIGUOUS_RE.search(text) else CheckStatus.failed)
    detail = (f"numbers: estimate={point[0]:g}, lo={lo[0]:g}, hi={hi[0]:g}, "
              f"p={reported[0]:g}{comparator}; CI level={ci_level}% (z={z_level:g}); "
              f"formula: {formula} -> p={expected_p:.6g}; "
              + ("internally consistent" if status is CheckStatus.passed else
                 "definitions may differ; candidate for review, not an author error"
                 if status is CheckStatus.cannot_run else "inconsistent with reported p"))
    return [_make("ci_vs_p_value", claim, cites, status, detail,
                  reported[0], expected_p, tol)]


def _correlation_p(claim: Claim, by_id: dict) -> list[Check]:
    """Pearson r with n and p: t = r*sqrt((n-2)/(1-r^2)); normal approx. gated."""
    text, cites = _quotes(claim, by_id)
    if not re.search(r"correlat", text + " " + " ".join(
            f"{v.context} {v.unit}" for v in claim.values), re.IGNORECASE):
        return []
    rval = next((v for v in _typed(claim, "estimate", "mean", "other")
                 if "correlat" in v.context.lower()
                 or re.search(r"\br\b", v.context, re.IGNORECASE)), None)
    nval = next(iter(_typed(claim, "n")), None)
    pval = next(iter(_typed(claim, "p_value")), None)
    if not (rval and nval and pval):
        return []
    r, n, reported = (parse_number(rval.value), parse_number(nval.value),
                      parse_number(pval.value))
    if not (r and n and reported) or n[0] < 10 or abs(r[0]) >= 1:
        return [_make("correlation_vs_p", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: correlation check needs |r|<1 and n>=10 "
                      "(normal approximation)")]
    t = r[0] * math.sqrt((n[0] - 2) / (1 - r[0] ** 2))
    expected_p = _two_sided_p(abs(t))
    tol = _tol(reported[1]) + max(1e-4, 0.01 * expected_p)
    status, detail = _judge("formula t=r*sqrt((n-2)/(1-r^2)), p=2*(1-Phi(|t|))",
                            reported[0], expected_p, tol,
                            bool(AMBIGUOUS_RE.search(text)))
    detail = (f"numbers: r={r[0]:g}, n={n[0]:g}; method=Pearson correlation (normal "
              f"approximation); assumptions=independent pairs; {detail}")
    return [_make("correlation_vs_p", claim, cites, status, detail,
                  reported[0], expected_p, tol)]


def _regression_t(claim: Claim, by_id: dict) -> list[Check]:
    """Coefficient with SE and p sharing a context: t=estimate/SE (normal approx.)."""
    text, cites = _quotes(claim, by_id)
    pval = next(iter(_typed(claim, "p_value")), None)
    if not pval:
        return []
    for est in _typed(claim, "estimate", "mean"):
        seval = next((v for v in _typed(claim, "se") if v.context == est.context), None)
        if not seval:
            continue
        point, se, reported = (parse_number(est.value), parse_number(seval.value),
                               parse_number(pval.value))
        if not (point and se and reported) or se[0] <= 0:
            return [_make("regression_t_vs_p", claim, cites, CheckStatus.cannot_run,
                          "definitions may differ: non-positive standard error")]
        t = point[0] / se[0]
        expected_p = _two_sided_p(abs(t))
        tol = _tol(reported[1]) + max(1e-4, 0.01 * expected_p)
        status, detail = _judge("formula t=estimate/SE, p=2*(1-Phi(|t|))",
                                reported[0], expected_p, tol,
                                bool(AMBIGUOUS_RE.search(text)))
        detail = (f"numbers: estimate={point[0]:g}, se={se[0]:g}; method=regression "
                  f"coefficient (normal approximation); assumptions=SE matches the "
                  f"estimate's context; {detail}")
        return [_make("regression_t_vs_p", claim, cites, status, detail,
                      reported[0], expected_p, tol)]
    return []


def _welch(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    means = [value for value in _typed(claim, "mean") if value.context]
    if len(means) < 2:
        return []
    groups = []
    for mean in means[:2]:
        sd = next((v for v in _typed(claim, "sd") if v.context == mean.context), None)
        size = next((v for v in _typed(claim, "n") if v.context == mean.context), None)
        if size is None:
            return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                          "group sizes not reported; Welch t cannot be computed")]
        if sd is None:
            return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                          "definitions may differ: group SD not reported")]
        groups.append((parse_number(mean.value), parse_number(sd.value), parse_number(size.value)))
    if any(any(item is None for item in group) for group in groups):
        return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: unparseable group statistics")]
    (m1, s1, n1), (m2, s2, n2) = groups
    if min(n1[0], n2[0]) <= 0:
        return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: non-positive group size")]
    variance = s1[0] ** 2 / n1[0] + s2[0] ** 2 / n2[0]
    if variance <= 0:
        return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                      "definitions may differ: zero variance")]
    t = (m1[0] - m2[0]) / math.sqrt(variance)
    expected_p = _two_sided_p(abs(t))
    reported = next(iter(_typed(claim, "p_value")), None)
    detail = (f"numbers: group1 mean={m1[0]:g}, sd={s1[0]:g}, n={n1[0]:g}; "
              f"group2 mean={m2[0]:g}, sd={s2[0]:g}, n={n2[0]:g}; "
              f"formula: t=(m1-m2)/sqrt(s1^2/n1+s2^2/n2), p=2*(1-Phi(|t|)) "
              "(normal approximation) -> p=" + f"{expected_p:.6g}")
    if reported is None:
        return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                      detail + "; definitions may differ: no p value reported")]
    parsed_p = parse_number(reported.value)
    if not parsed_p:
        return [_make("welch_two_groups", claim, cites, CheckStatus.cannot_run,
                      detail + "; definitions may differ: unparseable p")]
    tol = _tol(parsed_p[1]) + max(1e-4, 0.01 * expected_p)
    status, verdict = _judge("p comparison", parsed_p[0], expected_p, tol,
                             bool(AMBIGUOUS_RE.search(text)))
    return [_make("welch_two_groups", claim, cites, status,
                  detail + "; " + verdict, parsed_p[0], expected_p, tol)]


def _text_vs_table(claim: Claim, by_id: dict, tables: list[Chunk]) -> list[Check]:
    results: list[Check] = []
    for value in claim.values:
        number = parse_number(value.value)
        if not number or not value.context:
            continue  # without a shared context a table number is not evidence
        keywords = set(re.findall(r"[a-z]{4,}", value.context.lower()))
        if not keywords:
            continue
        for chunk in tables:
            body = re.sub(r"^\[[^\]]+\]\s*", "", chunk.text)  # drop the chunk id
            if not keywords & set(re.findall(r"[a-z]{4,}", body.lower())):
                continue
            cells = [parsed for token in NUM_RE.findall(body)
                     if (parsed := parse_number(token))]
            if not cells:
                continue
            quote = body[:240].strip()
            valid, _ = verify_citations([Citation(chunk_id=chunk.id, quote=quote)], by_id)
            if not valid:
                continue
            closest = min(cells, key=lambda item: abs(number[0] - item[0]))
            tol = _tol(number[1]) + _tol(closest[1])
            matched = abs(number[0] - closest[0]) <= tol
            detail = (f"numbers: text={number[0]:g}, table_candidate={closest[0]:g}; "
                      "formula: text_value == matching table cell; "
                      + ("internally consistent" if matched else
                         "definitions may differ; candidate for review, not an author error"))
            results.append(_make("text_vs_table", claim,
                                 _quotes(claim, by_id)[1] + valid,
                                 CheckStatus.passed if matched else CheckStatus.cannot_run,
                                 detail, number[0], closest[0], tol))
            break
    return results


def _ranges(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    problems: list[str] = []
    used: list[str] = []
    for value in claim.values:
        parsed = parse_number(value.value)
        if not parsed:
            continue
        number = parsed[0]
        used.append(f"{value.role}={number:g}")
        if value.role == "p_value" and not 0 <= number <= 1:
            problems.append(f"p={number} outside [0,1]")
        elif value.role == "percent" and not 0 <= number <= 100:
            problems.append(f"percent={number} outside [0,100]")
        elif value.role == "sd" and number < 0:
            problems.append(f"SD={number} is negative")
        elif value.role in {"estimate", "mean"} and re.search(r"\bAUC\b|C statistic", value.context, re.I):
            if not 0.5 <= number <= 1.0:
                problems.append(f"AUC/C={number} outside [0.5,1]")
    if not used:
        return []
    status = CheckStatus.failed if problems and not AMBIGUOUS_RE.search(text) else (
        CheckStatus.cannot_run if problems else CheckStatus.passed)
    return [_make("valid_ranges", claim, cites, status,
                  f"numbers: {', '.join(used)}; formula: p in [0,1], percent in [0,100], "
                  "AUC/C in [0.5,1], SD >= 0; "
                  + ("; ".join(problems) if problems else "internally consistent"))]


def _declared_comparison(claim: Claim, by_id: dict) -> list[Check]:
    text, cites = _quotes(claim, by_id)
    pval = next(iter(_typed(claim, "p_value")), None)
    if not pval:
        return []
    parsed = parse_number(pval.value)
    if not parsed:
        return []
    threshold = re.search(r"\bp\s*<\s*(0?\.\d+)", text)
    limit = float(threshold.group(1)) if threshold else 0.05
    significant = bool(re.search(r"\bsignificant(?:ly)?\b|\bimproved\b", text, re.I))
    nonsignificant = bool(re.search(r"\bnot significant\b|\bno significant\b|\bns\b", text, re.I))
    if not (significant or nonsignificant):
        return []
    number = parsed[0]
    ok = (number < limit) if significant else (number >= limit)
    status = CheckStatus.passed if ok else (
        CheckStatus.cannot_run if AMBIGUOUS_RE.search(text) else CheckStatus.failed)
    return [_make("declared_comparison", claim, cites, status,
                  f"numbers: p={number:g}, threshold={limit:g}; "
                  "formula: significant => p < threshold; "
                  + ("internally consistent" if ok else "contradicts the declared significance"))]


def _infer_values(claim: Claim, text: str) -> list[ReportedValue]:
    """Derive typed values from reported_values plus generic text patterns."""
    values: list[ReportedValue] = []
    for raw in claim.reported_values:
        if not parse_number(raw):
            continue
        low = raw.lower().strip()
        role = "p_value" if low.startswith("p") or low.startswith("<") else (
            "percent" if "%" in raw else "other")
        values.append(ReportedValue(role=role, value=raw))
    match = re.search(r"([\d.]+)\s*\(\s*(?:\d+%\s*)?CI\s*([\d.]+)\s*(?:to|[-–])\s*([\d.]+)",
                      text, re.IGNORECASE)
    if match:
        context = "odds ratio" if _is_ratio(claim, text) else ""
        values += [ReportedValue(role="estimate", value=match.group(1), context=context),
                   ReportedValue(role="ci_low", value=match.group(2)),
                   ReportedValue(role="ci_high", value=match.group(3))]
    match = re.search(r"(\d[\d,]*)\s*\(\s*([\d.]+)%\s*\)\s*of\s+(\d[\d,]*)", text, re.IGNORECASE)
    if match:
        values += [ReportedValue(role="n", value=match.group(1)),
                   ReportedValue(role="percent", value=match.group(2)),
                   ReportedValue(role="n", value=match.group(3))]
    elif re.search(r"[\d.]+\s*%\s+of\s+\d[\d,]*", text, re.IGNORECASE):
        match = re.search(r"([\d.]+)\s*%\s+of\s+(\d[\d,]*)", text, re.IGNORECASE)
        if match:
            values += [ReportedValue(role="percent", value=match.group(1)),
                       ReportedValue(role="n", value=match.group(2))]
    return values


CHECKS = (_percent_count, _sum_parts, _estimate_ci, _ci_p, _correlation_p,
          _regression_t, _welch, _ranges, _declared_comparison)


def run_checks(claims: list[Claim], chunks: list[Chunk],
               timeout_s: float = 20.0) -> tuple[list[Check], dict[str, list[Check]]]:
    """Return all checks plus a claim-id index. Each claim/check is isolated."""
    by_id = {chunk.id: chunk for chunk in chunks}
    tables = [chunk for chunk in chunks if chunk.kind in {"table", "sheet"}]
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    all_checks: list[Check] = []
    indexed: dict[str, list[Check]] = {}
    for claim in claims:
        if not claim.values and claim.reported_values:
            claim.values = _infer_values(claim, _quotes(claim, by_id)[0])
        if time.monotonic() > deadline:
            timeout = _make("numeric_timeout", claim, _quotes(claim, by_id)[1],
                            CheckStatus.cannot_run,
                            f"numeric checks stopped after {timeout_s:g}s")
            all_checks.append(timeout)
            indexed.setdefault(claim.id, []).append(timeout)
            break
        for check in CHECKS + (lambda c, b: _text_vs_table(c, b, tables),):
            try:
                produced = check(claim, by_id)
            except Exception as exc:
                produced = [_make(getattr(check, "__name__", "numeric_check"), claim,
                                  _quotes(claim, by_id)[1], CheckStatus.cannot_run,
                                  f"check error: {type(exc).__name__}: {exc}")]
            for item in produced:
                all_checks.append(item)
                indexed.setdefault(claim.id, []).append(item)
    return all_checks, indexed
