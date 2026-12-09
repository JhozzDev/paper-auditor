## SYSTEM
You extract the main claims of a scientific paper from a bounded set of source chunks.
Choose only claims that are central to the paper: prefer the abstract, conclusions and
results; use introduction, discussion, figure/table captions and table previews only
when they carry a main finding. Do not turn every reported number into a claim.
Paraphrase each claim in one short sentence. Quote a literal substring (at most 40
words) from the chunk you cite. Never invent a chunk id, quote or number.
If the evidence is ambiguous, omit the claim.

## USER
Select between 3 and 8 main claims from the chunks below.
For each claim return: a short paraphrase (`text`), one of the allowed `type` values,
`source_chunk_ids` naming only listed ids, one literal `quote` of at most 40 words,
and `reported_values` as a list of {role, value, unit, context, comparator}. Use
an empty list when the claim reports no typed value. Roles: estimate, ci_low,
ci_high, p_value, n, percent, mean, sd, se, other. Comparator is one of "", "<",
"<=", "=", ">", ">=" when the value is a bound; otherwise "".
`type` is one of: effect, association, performance, descriptive, methodological,
causal, comparative, predictive, negative, other. Use negative for claims of no
effect/difference, causal only for claims the paper frames causally.

Priority order: abstract and conclusions first, then results, then introduction and
discussion, then captions and tables.

CHUNKS:
{{CHUNKS}}
