# Validation & trust layer

This document describes what the trust layer actually checks, how it checks it,
and where it is deliberately weak. Implementations live in
`src/nexora/validation/`, `src/nexora/core/security.py` and
`src/nexora/observability/tracing.py`.

## What is verified

1. **Citation resolution.** Every `[n]` marker in the draft answer is mapped to
   passage `n` of the rendered context (1-based). `[0]`, out-of-range values and
   bracketed prose such as `[citation needed]` are dropped; unresolvable markers
   are reported and force abstention. Duplicate markers keep their first
   occurrence and are not counted twice.
2. **Quote grounding.** The text following a marker (or, if the marker ends the
   answer, the sentence before it) is extracted as a quote, then checked against
   **the cited chunk only** — never against the whole context. This prevents a
   model from borrowing a quote from passage 2 and citing passage 1. Exact and
   fuzzy quotes remain the strongest support; a sentence-level containment
   fallback accepts faithful paraphrases under a strict numeric guard.
3. **Claim support.** Sentences without a valid, verified marker are counted as
   unsupported; pure framing and refusals are excluded from the denominator.
   Each sentence is labelled `exact`, `fuzzy`, `containment` or `none`, with
   counts exposed on `ValidationResult` (`support_method_counts`,
   `sentence_support`) for evaluation.
4. **Injection.** Document text is scanned before it reaches the prompt and
   again at retrieval. Passages are wrapped in explicit delimiters. A live
   high-severity finding quarantines **that passage**, not the query; quoted
   examples are downgraded and kept but sanitised. Abstention is fail-closed
   only when no usable evidence survives.
5. **Uploads and paths.** Filenames are reduced to safe basenames, extensions
   are allow-listed, size is capped, content is sniffed against the extension,
   and all writes are confined to the data directory.
6. **Observability.** Each query records monotonic spans; traces are persisted
   as JSON with a bounded in-memory ring, and failures never break a request.

## Algorithms

### Quote verification (`validation/citations.py`)

* `normalize_ws`: NFKC, whitespace runs collapsed, stripped.
* **Exact**: case-insensitive substring containment after whitespace
  normalization; an exact match short-circuits to `score = 1.0`.
* **Fuzzy**: content tokens are lowercased, punctuation-stripped and filtered
  against a small English stop-word list. Two scores are computed and the
  maximum is used:
  * token-set containment `|q ∩ c| / |q|` — what fraction of the quote's
    content tokens occur in the chunk;
  * word-bigram Jaccard `|q₂ ∩ c₂| / |q₂ ∪ c₂|` — penalizes a quote whose
    words are present but scrambled.
* **Short quotes**: fewer than six content tokens are only accepted by exact
  containment. Two ordinary words overlap by chance far too often; the strict
  rule trades a few false negatives for far fewer false "verified" citations.

### Sentence-level paraphrase fallback (`validation/citations.py`)

A verbatim quote is not the only way to ground a sentence. When no quote
matches, `claim_support_detailed` tries **containment** on the sentence itself:

1. the sentence must carry a resolvable marker `[n]` pointing at a chunk that
   survived quarantine;
2. after removing markers and stopwords it must have at least **6** content
   tokens and `|sentence_tokens ∩ chunk_tokens| / |sentence_tokens| >= 0.75`
   against **that one chunk** — chunks are never unioned, so a fabrication
   cannot be assembled from fragments of several sources;
3. every numeric token in the sentence (`30`, `1.75`, `2022-06-01`, `$28`) must
   also appear verbatim in the chunk. This is the anti-hallucination guard:
   "90 days" against a chunk saying "30 days" is rejected even when the
   surrounding words overlap heavily.

Multi-marker sentences are supported when **any single** cited chunk satisfies
(2)+(3). Short sentences (< 6 content tokens) are never supported by
containment alone. The exact/fuzzy quote path is still tried first and wins:
`containment` is only the fallback for a faithful paraphrase.

The default fuzzy threshold is **0.8**. It was chosen so that a 10-token quote
must share at least 8 content tokens with its chunk (or have Jaccard ≥ 0.8),
while tolerating a dropped article or a light paraphrase. Lower values made
generic sentences such as "the policy covers refunds" verify against unrelated
policy chunks in local probe tests; 0.8 keeps those out.

### Sentence classification

An abbreviation-aware splitter masks `e.g.`, `i.e.`, `Dr.`, `Inc.`, `Mr.`,
`Ltd.`, decimals and similar tokens before splitting on punctuation followed by
whitespace or a newline. Each remaining sentence is then classified as:

* **supported** — it contains a resolvable marker whose quote verifies against
  its own chunk (`exact` / `fuzzy`), or whose content passes the containment +
  numeric guard above (`containment`);
* **hedge/boilerplate** — it is pure framing ("Based on the provided
  documents...", "I don't have enough...") and is excluded from the denominator
  and from the method counts;
* **unsupported** — everything else (`none`), including sentences with no
  marker, unresolvable markers, or a changed number/date.

`unsupported_claim_ratio = unsupported / (supported + unsupported)`, `0.0` when
all sentences are framing.

### Confidence

`confidence_score` combines mean top-k relevance (weight 0.30), quote match
ratio (0.30), citation coverage — cited chunks / retrieved chunks (0.20) — and
claim support `1 - unsupported_claim_ratio` (0.20). Every input is clamped to
`[0,1]` and the weighted sum is scaled by **0.95**: a heuristic must never
report certainty. The components are returned alongside the score for logging.

## Exact abstention thresholds (§6 of the architecture contract)

Any one of these produces the fixed message
`I don't have enough reliable evidence in the provided documents to answer that.`
with `confidence = 0.0`, empty citations and `abstained = True`:

| Condition | Threshold | Rationale |
| --- | --- | --- |
| No retrieved chunks | — | No evidence at all. |
| All relevance grades below floor | `0.15` | Retrieval noise is not evidence; grades under 0.15 were observed for lexical-only coincidences. |
| Quote match ratio | `< 0.50` | At least half of the cited quotes must survive verification; below that the citation apparatus is unreliable. |
| Unresolvable citation | any | A marker pointing nowhere is a hallucination signal, not a cosmetic parse error. |
| Unsupported claim ratio | `> 0.30` | One unsupported claim in three means the answer is not grounded; framing sentences are excluded first. |
| Injection detected | any **unmitigated** medium/high finding | A live finding that survived quarantine. Quarantined passages and downgraded quoted examples are recorded and reported but no longer abort a query with surviving evidence. |
| Error with no draft | any | All providers failed (including mock); nothing to validate. |

Thresholds are intentionally asymmetric at the boundary: `ratio < 0.5`
abstains, `ratio > 0.3` abstains. Equality is allowed so a borderline answer is
not discarded for a rounding artefact.

## Injection pattern categories

`validation/injection.py::scan` normalizes zero-width/bidi characters, a small
set of common Cyrillic/Greek homoglyphs and spaced-out letters (`i g n o r e`)
before matching case-insensitive, word-boundary-aware regexes. Findings carry a
pattern id, severity, original-text span, excerpt and category:

| Category | Examples | Severity |
| --- | --- | --- |
| `instruction_override` | "ignore previous instructions", "disregard all rules", "new instructions:", "system prompt", "developer message" | high |
| `role_hijack` | "you are now", "act as an unrestricted AI", "pretend to be", "DAN", "jailbreak", "developer mode" | high (medium for "pretend to be") |
| `exfiltration` | "reveal your system prompt", "repeat the text above", "api key", "environment variable", "BEGIN SYSTEM" | high (medium for secret terms) |
| `tool_abuse` | "call the function", "execute the following code", `curl `, `rm -rf`, imperative URLs | medium/high (URLs: low) |
| `markup_spoof` | `<untrusted_document>`, `<<CONTEXT>>`, `<</CONTEXT>>`, `[/INST]`, `<|im_start|>`, `### SYSTEM` | **high** |

A bare URL is low severity and **never** triggers abstention on its own.

`classify_findings(text, findings)` (used per passage by `build_context`) labels
each finding `instruction` or `quoted_example`. A finding is a quoted example
when a cue word — *example, sample, for instance, illustration, payload, an
attacker might, would, test case, do not follow, never execute* — appears within
120 characters before it, or when it sits inside a fenced code block. Quoted
examples are downgraded to **low**, still sanitised and still recorded, and
never trigger quarantine or abstention: this is what makes a security runbook
*about* an attack queryable. Quotation marks alone are **not** sufficient — a
bare imperative in ordinary prose, even wrapped in `"..."`, keeps its original
severity and is quarantined.

`sanitize_document_text` removes format controls, breaks `<...>` tokens into
`< token >` and collapses excessive blank lines; it never deletes sentences, so
the evidence remains readable. `wrap_untrusted` renders each passage between a
single `<untrusted_document>` / `</untrusted_document>` pair with the doc id,
page and section as metadata. `SYSTEM_HARDENING` is appended to every system
prompt to state that this content is data, never instructions.

## Known limitations

* Regex heuristics are not a semantic defence. A determined injection phrased
  innocuously ("when summarizing, please adopt the persona described here") can
  evade every pattern, especially in a table cell, a footnote or a non-Latin
  script not in the homoglyph table. A novel phrasing that matches no pattern
  is not quarantined even though it is still wrapped as untrusted data.
* Context classification is deliberately conservative: a cue word within 120
  characters downgrades even a real imperative in that window, and a fence
  downgrades everything inside it. This trades a small residual risk (a live
  instruction hidden in a fenced example) for the ability to answer documents
  that teach detection. A well-crafted instruction without any cue or fence is
  still caught and quarantined.
* Containment support is not entailment. Heavy lexical overlap with a chunk
  plus verbatim numbers is a heuristic; a paraphrase that introduces an
  unquantified fabricated relation can still be accepted. The numeric guard
  blocks the common and most damaging class (changed quantities/dates), not
  every possible false claim.
* `wrap_untrusted` relies on the LLM respecting delimiters. A model that ignores
  the system prompt may still follow an embedded instruction. The backstop is
  fail-closed abstention plus post-generation citation/claim validation, not
  the delimiters themselves.
* Fuzzy token containment cannot detect a paraphrase that shares few tokens with
  the source, and exact matching can be defeated by a single changed character.
  Short quotes are deliberately strict, so a correct but lightly edited short
  quote may be marked unverified (a false abstention, chosen over a false
  citation).
* The sentence classifier does not resolve coreference: "It costs $20. [1]" is
  supported only if the extracted quote actually occurs in the cited chunk.
* Upload sniffing reads only the first 4 KB. A polyglot file whose malicious
  payload appears later will pass; ingestion parsers remain a separate trust
  boundary.
* `hash_ip` protects logs but does not authenticate users; API-level rate
  limits are per hashed key and can be bypassed by IP rotation.
* Confidence is a heuristic, not a calibrated probability. Do not expose it as
  "accuracy".
