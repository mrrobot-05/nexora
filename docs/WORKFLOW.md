# Nexora agentic workflow (`src/nexora/graph`)

This document is the implementation record for stage 6.  It describes the
compiled LangGraph workflow, its routing rules, scoring heuristics and the
deliberate deviations from `docs/ARCHITECTURE.md` §6.  The architecture document
remains the authoritative domain contract; this file documents *reality*.

---

## 1. Public surface

```python
from nexora.graph import (
    GraphNodes, GraphState, NexoraGraph,
    answer_sync, build_graph, build_workflow, initial_state, reset_graph_cache,
)

graph = build_graph(settings, repo)          # cached per process
response = await graph.answer(QueryRequest(query="What is the refund window?"))
response = answer_sync(request)              # scripts/tests (refuses a running loop)
```

The public facade method is exactly:

```python
class NexoraGraph:
    async def answer(self, request: QueryRequest) -> QueryResponse: ...
```

An API stage should call `build_graph(settings, repo)` once at startup and keep
the returned object as an application dependency; it must not construct nodes or
a retriever itself.  `build_index_stack(settings, repo)` supplies the indexer and
`HybridRetriever`; `ProviderRegistry` + `LLMRouter` supply the LLM fallback chain;
`GraphNodes` owns all node logic.  `repo.save_trace(...)` and a `TraceStore` JSON
file are written on every call.  `answer()` raises `ValidationError` only for an
invalid request; provider/retrieval failures become an abstained `QueryResponse`.

---

## 2. Nodes

Every node is `async def name(state: GraphState) -> dict`, returns a **partial**
state dict, never mutates its input, and is wrapped in
`nexora.observability.tracing.timed_node`.  A thin adapter re-merges node-specific
telemetry (token counts, provider, decision flags) into `state["metrics"]`,
because `timed_node` otherwise replaces that mapping with its timing entry.

| # | Node | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `parse_query` | `request` | normalized **redacted** `query`, `query_blocked`, `doc_ids`, `trace_id`, `rewritten_queries=[]`, `retrieval_loops=0`, `repair_loops=0`, `error`, `injection_detected`, `metrics` |
| 2 | `retrieve` | `query`, `doc_ids`, `request.top_k`, `retrieval_loops` | `retrieved`, `dense_candidates`, `sparse_candidates`, `retrieval_loops+1`, retrieval timings in `metrics` |
| 3 | `screen_passages` | `retrieved` | **redacted** `retrieved`, `quarantined`, `findings`, `redactions`, `injection_reasons`, `injection_detected`, `injection_mitigated`, optional `error` |
| 4 | `grade` | `retrieved` (redacted), `query`, `retrieval_loops` | `relevance_scores`, `should_rewrite`, advisory `evidence_sufficient`, best/strong counts in `metrics` |
| 5 | `rewrite` | `query`, `retrieved` (redacted), `relevance_scores`, `rewritten_queries` | reformulated `query`, appended `rewritten_queries` |
| 6 | `build_context` | `retrieved` (redacted) | numbered `context`, **budget-filtered** `retrieved` (keeps citation numbering aligned), optional `error` |
| 7 | `generate` | `query`, `context`, unmitigated injection/error | `draft_answer`, `provider`, `metrics["llm"]` (tokens, model, latency, cache) |
| 8 | `validate_citations` | `draft_answer`, `retrieved`, injection flag | `parsed_citations`, `validation`, `should_repair`, verification ratios in `metrics` |
| 9 | `repair` | `query` (redacted), `draft_answer`, `context`, `validation.reasons`, `repair_loops` | revised `draft_answer`, `repair_loops+1`, `metrics["repair_llm"]` |
| 10 | `abstain` | `validation`, `error`, `trace_id` | `abstain=True`, fixed `answer_payload` |
| 11 | `finalize` | `draft_answer`, `parsed_citations`, `retrieved`, `validation`, `trace_id` | `answer_payload` with renumbered citations and confidence |

The ordering is `parse_query (redact query; block if high/medium) → retrieve →
screen_passages → grade → rewrite → build_context → generate`: every query and
passage that can reach a prompt is redacted first, so `grade`, `rewrite`,
`generate` and `repair` never see matched instruction text. Screening covers
passage text **and metadata** (`section`, `doc_id`, `filename`, with a poisoned
`chunk_id` dropping the passage). The mitigation is **redaction**, not abstention:
a detection alone keeps the run answerable; only a blocked query or unusable
evidence abstains.

Node implementation notes:

* **parse_query** NFKC-normalizes, collapses whitespace and collapses repeated
  trailing `?` noise to one `?`; length must be 1..4000 or `ValidationError` is
  raised.  It scans the *query itself* with `validation.injection.scan()` and
  redacts every match with `redact_findings`; all downstream prompts use the
  redacted query. A high/medium finding sets `query_blocked` and routes straight
  to `abstain` **before** `retrieve`/`grade`, with an honest "query was blocked"
  error; a low-severity match is redacted and the query stays answerable.
* **retrieve** calls `retriever.retrieve(query, top_k=..., doc_ids=...,
  return_candidates=True)` synchronously or asynchronously (both are supported).
  Failures set `error` and empty results; the graph does not crash.
* **rewrite** asks for `{"rewritten_queries": ["...", "..."]}` via one
  `complete_json` call.  Boilerplate echoed by the deterministic JSON path is
  filtered, and terms are borrowed only from passages scoring ≥ 0.30; otherwise
  a deterministic expansion (two longest distinctive terms from the best
  relevant chunk that are absent from the query) is used.  The node never fails.
* **screen_passages** runs immediately after each retrieval. It scans the whole
  passage (segmented, no truncation or 50-finding cap) and `redact_findings`
  replaces **every** matched span (high and low severity) with a stable
  `[redacted: category]` marker. Metadata is screened centrally too: `section`,
  `doc_id` and `filename` become fixed labels when they contain a finding, and a
  poisoned `chunk_id` drops the passage. Cue words, fences and quotation marks
  are not trust signals. A passage with fewer than 40 characters of non-marker
  text, or more than 200 findings, is dropped and recorded in
  `state["quarantined"]`; if nothing survives, `error` is
  `"all retrieved passages were quarantined (prompt injection)"`.
  `injection_detected` means "detected and redacted". It is diagnostic: reasons
  such as `"3 instruction fragments redacted"` are carried on
  `validation.reasons`, and surviving evidence is still answered.
* **build_context** only renders and budget-filters the already-redacted
  passages. Numbering is assigned by `render_context` *after* screening, so `[n]`
  is contiguous against the surviving `retrieved`. `_lead_excerpt` never derives
  a header lead from a redacted span.
* **generate** skips the LLM only for an *unmitigated* injection, a set error or
  an empty context. A mitigated detection is diagnostic and may still be
  answered, because the injected text is no longer in the prompt.
* **validate_citations** passes only unmitigated injection to `validate_answer`;
  on a redacted detection it restores `injection_detected=True` and the
  redaction/quarantine reasons on the result without letting the flag trigger
  abstention. `sentence_support` / `support_method_counts` from the
  containment fallback are surfaced on `ValidationResult`. It delegates the
  actual parse/verify/score step to `validation.citations.validate_answer`.
* **finalize** strips citations whose `chunk_id` is not in `retrieved`, renumbers
  `Citation.index` to contiguous `1..n` **in answer order**, and rewrites the
  answer's `[n]` markers to match.  For example a draft `[1] "a" [3] "b"` with
  citations 1 and 3 becomes `[1] "a" [2] "b"` with citations 1 and 2.

---

## 3. Routing

Compiled edges (from `graph.get_graph().edges`):

```
(__start__, parse_query)              (grade, build_context)
(parse_query, retrieve)               (grade, abstain)
(retrieve, screen_passages)           (build_context, generate)
(screen_passages, grade)              (generate, validate_citations)
(grade, rewrite)                      (validate_citations, repair)
(rewrite, retrieve)                   (validate_citations, abstain)
(repair, validate_citations)          (abstain, __end__)
(validate_citations, finalize)        (finalize, __end__)
(finalize, __end__)
```

`retrieve` is therefore reachable twice (directly from `parse_query` and via
`rewrite`), and `validate_citations` is reachable twice (from `generate` and from
`repair`).

| From | Condition | Target |
| --- | --- | --- |
| `parse_query` | `query_blocked` or `error` set (query blocked) | `abstain` |
| `parse_query` | otherwise | `retrieve` |
| `grade` | `error` set (retrieval failed) | `abstain` |
| `grade` | `should_rewrite` | `rewrite` |
| `grade` | `evidence_sufficient` | `build_context` |
| `grade` | otherwise (no evidence, no loops left) | `abstain` |
| `validate_citations` | unmitigated injection detected | `abstain` |
| `validate_citations` | `error` and no draft | `abstain` |
| `validate_citations` | `should_repair` | `repair` |
| `validate_citations` | `validation.passed` | `finalize` |
| `validate_citations` | otherwise | `abstain` |

`should_repair` is recomputed after repair with `repair_loops == 1`, so the repair
cycle always terminates.

---

## 4. Relevance grading

The deterministic heuristic is always computed:

```
grade(c) = 0.55 * fusion(c) + 0.30 * lexical(c) + 0.15 * title(c)
```

* `fusion(c) = clamp(score_rrf(c) / (2 / (rrf_k + 1)), 0, 1)`.  This is min-max
  normalization against the *theoretical* RRF range: the maximum is reached when
  a chunk ranks first in both retrieval legs.  With `rrf_k = 60`, `max = 2/61 ≈
  0.032787`.  Normalizing against the observed batch instead would give the best
  chunk a constant 0.55 and make an entirely unrelated query look relevant.
* `lexical(c)` is the Jaccard overlap of content tokens (stopwords removed) of
  the query with `text + filename + section`.
* `title(c)` is 1 when a query term of length ≥ 4 matches the section or
  filename, else 0.

Worked numbers (`rrf_k = 60`, query *"What is the refund window?"*):

| Chunk | RRF score | fusion | lexical | title | grade |
| --- | --- | --- | --- | --- | --- |
| refund policy | 0.032787 | 1.000 | 0.091 | 1 | `0.55 + 0.027 + 0.15 = 0.727` |
| cooking | 0.032258 | 0.984 | 0.000 | 0 | `0.541 + 0 + 0 = 0.541` |
| leave policy | 0.031746 | 0.968 | 0.000 | 0 | `0.532` |

For the unrelated query *"What is the capital of Mongolia?"* the best RRF score
is 0.016393 → `fusion = 0.5`, `lexical = 0`, `title = 0` → **grade = 0.275**,
below the 0.45 floor.

Decisions:

```
best               = max(relevance_scores.values(), default=0)
strong             = count(score >= 0.30)
evidence_sufficient = best >= 0.45 and (len(retrieved) <= 1 or strong >= 2)
should_rewrite      = not sufficient and best < 0.45
                      and retrieval_loops < max_graph_retrieval_loops
                      and enable_query_rewrite and bool(query)
```

The two-chunk corroboration rule prevents a single high-scoring but accidental
hit from being accepted.  Its single-passage exception is required so that a
`doc_ids`-filtered query (which can legitimately return one chunk) can still be
answered.

When `enable_llm_grading` is present and true (it is read with
`getattr(settings, "enable_llm_grading", False)` and is intentionally **not** a
field of `Settings`), one `complete_json` call refines the heuristic: each
returned score is clamped to `[0, 1]` and blended 50/50 with the heuristic value.
Any error falls back to the heuristic unchanged.  The requested JSON schema is:

```json
{"scores": [{"chunk_id": "string", "score": 0.0}],
 "sufficient": true,
 "reasons": ["string"]}
```

---

## 5. Loop budgets

* `retrieve` increments `retrieval_loops`.  With the default
  `max_graph_retrieval_loops = 2` and the strict `<` comparison in `grade`, at
  most **one rewrite / two retrieval passes** occur: pass 1 sets `loops = 1`
  (rewrite allowed), pass 2 sets `loops = 2` (rewrite blocked).
* `repair` increments `repair_loops`; `should_repair` requires `repair_loops < 1`,
  so there is at most **one repair / two validation passes**.
* `NexoraGraph` invokes with `recursion_limit = 40` as a final backstop.

---

## 6. Abstention matrix

Any row forces the terminal `abstain` node:

| Trigger | Detected by | `validation.reasons` example |
| --- | --- | --- |
| Blocked user query (high/medium finding) | `parse_query` / `route_after_parse` | `the user query was blocked because it contained a prompt injection` |
| No retrieved chunks / all below floor | `grade`, `validate_answer` | `no retrieved chunks` |
| `quote_match_ratio < 0.5` | `validate_answer` | `quote match ratio 0.33 is below 0.50` |
| Unresolvable `[n]` | `parse_citations` | `citation marker [9] has no matching passage` |
| Refusal emitted as answer text | `validation/refusal.py` via `should_abstain` | `the model emitted a refusal instead of an answer` |
| `unsupported_claim_ratio > 0.3` | `claim_support` | `unsupported claim ratio 0.50 exceeds 0.30` |
| Unmitigated injection in the **query** | `scan()` / `_unmitigated_injection()` | `prompt injection detected in untrusted document text` |
| All passages dropped by screening | `screen_passages` | `all retrieved passages were quarantined (prompt injection)` |
| Retrieval or LLM failure | `retrieve` / `generate` | the caught error text |
| Empty context after budgeting | `build_context` | `no context` |

The abstention text is the fixed `validation.citations.ABSTENTION_MESSAGE`, with
`confidence = 0.0`, no citations and `abstained = True`.  A repair is attempted
**only** for citation problems (low quote ratio or unresolvable markers) and
never for injection, missing evidence or an error.

---

## 7. Confidence

`finalize` calls `validation.policy.confidence_score`:

```
relevance         = mean of the relevance grades (all retrieved chunks)
quote_match       = validation.quote_match_ratio
citation_coverage = |cited chunk ids ∩ retrieved chunk ids| / |retrieved|
claim_support     = 1 - validation.unsupported_claim_ratio

confidence = min(0.95, 0.95 * (0.30*relevance + 0.30*quote_match
                              + 0.20*citation_coverage + 0.20*claim_support))
```

Worked numbers from an offline run: `relevance = 0.6003`, `quote_match = 1.0`,
`coverage = 1.0`, `claim_support = 1.0` →
`0.95 * (0.1801 + 0.30 + 0.20 + 0.20) = 0.8361`.  The 0.95 cap is a permanent
acknowledgement that a heuristic cannot claim certainty.

---

## 8. Context token budget

`render_context(passages, budget_tokens=6000)` builds each passage atomically:

```
[n] <verbatim lead> file=<filename> page=<page|-> section=<section|->
<untrusted_document>
doc_id: ...
page: ...
section: ...
<sanitized text>
</untrusted_document>
```

* Passages are already redacted by `screen_passages` before this node runs;
  `sanitize_document_text` → `wrap_untrusted` supply the shared delimiter
  contract and sanitize the text and every provenance field before rendering.
* Token cost is measured with `ingestion.chunking.count_tokens` for the **whole**
  block.  Blocks are added in retrieval order until the next one would exceed
  the budget; rendering then stops.  The returned `(context, kept_passages)`
  pair keeps `[n]` aligned to `kept_passages[n-1]`, and `build_context` replaces
  `state["retrieved"]` with `kept_passages`.  A passage number is never emitted
  without its complete block.
* The budget is read as `getattr(settings, "context_token_budget", 6000)` — no
  new `Settings` field was introduced (see deviations).
* When nothing fits, `error = "no context"` and generation is skipped.

---

## 9. Prompt contract forced by `MockProvider`

`MockProvider` (the offline default and CI safety net) has two behaviours that
the prompts must accommodate.  Both are handled entirely in `graph/prompts.py`
and `graph/nodes.py`; **no change to `llm/**` was necessary**.

1. **Context markers.**  It parses only text between `<<CONTEXT>>` and
   `<</CONTEXT>>`, and treats a line starting with `[n]` as a passage whose text
   is whatever follows the marker.  A bare header
   `[1] file=x.md page=1 section=-` makes it quote the header instead of the
   document, which fails citation verification.  The numbered header therefore
   begins with a **short verbatim lead** (first sentence(s), ≥ 4 words) copied
   from the same document, followed by the provenance fields.  The full
   `<untrusted_document>` block still follows, and `SYSTEM_ANSWER` explicitly
   declares headers, leads and block contents equally untrusted.  Result:
   `[1] "Refund policy: refunds are allowed within 30 days of purchase."`, whose
   quote verifies exactly.
2. **Adjacent quotes.**  The mock emits `[1] "a." [2] "b."` on one line;
   `extract_quote` needs a line/sentence boundary after each quote to isolate the
   supporting span.  `_normalized_answer` inserts a newline after a quote that
   is followed by another numbered marker (whitespace only — no words change).
3. **JSON mode.**  `LLMRouter.complete_json` appends a system message asking for
   JSON, which the mock can echo back as the "rewrite".  `_plausible_rewrite`
   rejects strings containing JSON boilerplate or sharing no token with the
   query, so a deterministic expansion is used instead.

The answer system prompt deliberately avoids the literal token `abstain` (the
mock treats it as an abstention sentinel); it says "does not answer the question"
and quotes the fixed abstention sentence instead.

---

## 10. Sequence diagrams

Successful run (single retrieval pass):

```
 Client        NexoraGraph        parse  retrieve  grade  ctx  generate  validate  finalize
   | answer()        |              |       |        |      |      |         |         |
   |---------------->|              |       |        |      |      |         |         |
   |                 |--- state --->|       |        |      |      |         |         |
   |                 |              |-- q -->|        |      |      |         |         |
   |                 |              |       |--chunks->|      |      |         |         |
   |                 |              |       |        |-- ok ->|      |         |         |
   |                 |              |       |        |      |-- ctx -->|         |         |
   |                 |              |       |        |      |      |--draft-->|         |
   |                 |              |       |        |      |      |         |-- payload
   |<-- QueryResponse (trace persisted to TraceStore + repo) --------------------------|
```

Repaired run (failed citation → repair → revalidation):

```
   generate -> validate_citations --should_repair--> repair --new draft--> validate_citations
                      |                                                        |
                 (quote ratio 0.33)                                       (ratio 1.0, passed)
                                                                                 |
                                                                              finalize
```

No-evidence run: `grade --not sufficient, no loops--> abstain --fixed message--> END`.

---

## 11. Deviations from ARCHITECTURE §6

| Deviation | Justification |
| --- | --- |
| `repair` returns to `validate_citations`, not `generate` | Per stage-6 instruction.  Repair changes only citation markers/quotes, so revalidation is the correct next check; a second full generation would discard the preserved content and add cost.  The `repair_loops < 1` guard prevents cycling. |
| `evidence_sufficient` allows one strong chunk when only one passage was retrieved | The specified "two chunks ≥ 0.30" rule would make every `doc_ids`-filtered query abstain. |
| RRF normalized against its theoretical max rather than observed min-max | Observed min-max makes the top chunk score a constant 0.55 and cannot distinguish an unrelated query (0.275 with the documented scale) from a relevant one (0.727). |
| Leading verbatim excerpt on each numbered header and newline after adjacent mock quotes | Required by the real `MockProvider` for offline/CI citation verification; see §9. |
| `injection_detected` and `evidence_sufficient` are returned as advisory node outputs, but routing reads `validation.injection_detected` / `metrics["evidence_sufficient"]` | LangGraph drops keys not declared in the frozen `GraphState` TypedDict; the mirrored channels survive the compiled graph. |
| `enable_llm_grading` and `context_token_budget` read via `getattr` with defaults | Avoids modifying the frozen `Settings` contract owned by stage 1. |
| Retrieval-loop condition is `< max_graph_retrieval_loops` with the counter incremented in `retrieve` | Follows the stage-6 instruction literally; effective budget is documented in §5. |
| Redaction at screening instead of whole-query abort on detection | A document *about* prompt injection must stay queryable. `screen_passages` redacts every matched span before grade/rewrite/answer; only passages left with <40 usable characters are dropped. Cue words/fences are not trust signals. Detection is reported in `validation.reasons` and does not force abstention while evidence survives. |
