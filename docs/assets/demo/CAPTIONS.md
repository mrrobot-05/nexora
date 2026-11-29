# Nexora SPA demo frames

- `spa/ask-empty.png` — Ask landing state: empty conversation and example prompts "What is the refund window?", "Summarise the key policy obligations.", "Which documents mention data retention?"; Top K Auto (—), filter "All documents"; health Connected / Operational, 5 documents and 30 chunks, embedder BAAI/bge-small-en-… (v1.5), providers gemini (primary) and mock, version v0.1.0.
- `spa/ask-answer.png` — Question "What is the refund window?"; grounded answer "Refunds are available within 30 calendar days of purchase [1] "within 30 calendar days of purchase"."; confidence Medium · 66%; Sources (1); 126.4 ms; trace tr_061fcb2c62e34a2….
- `spa/ask-sources.png` — Sources drawer open: "1 passage cited in this answer"; citation 1 pricing-faq.txt with quote "within 30 calendar days of purchase".
- `spa/documents.png` — Documents page: 5 documents in the corpus; all ready — pricing-faq.txt 1 chunk (ready), api-reference.html 6 chunks (ready), security-runbook.md 8 chunks (ready), nexora-product-spec.docx 7 chunks (ready), employee-handbook.pdf 8 chunks (ready); sidebar total 5 documents / 30 chunks.
- `spa/evaluation.png` — Evaluation page: GOLDEN SET 48 evaluation cases Easy ×12 Medium ×14 Hard ×22 data\eval\golden.jsonl; Server default (gemini); case limit 48, concurrency 1 (sequential); Most recent 9 runs; no run started.
- `spa/traces.png` — Traces page: 50 rows visible; newest "What is the refund window?" trace tr_061fcb2c62e34a25b56303cf380fb4aa, outcome answered, provider gemini, confidence 0.6568, latency 92.9 ms, created Nov 30, 2026, 01:30 AM.
- `spa/spa-demo.webm` — Screen recording of the same flow with ~1800 ms pauses; duration 30.56 s.
