/**
 * TypeScript mirrors of the v1 HTTP contract documented in docs/API.md.
 *
 * The backend ignores unknown fields and fills defaults for missing ones, so
 * every optional field here is defensive: the UI must survive a partially
 * populated response. Field names and nesting match the wire exactly.
 */

export type ConnectionState = 'loading' | 'ok' | 'degraded' | 'offline'

export interface HealthResponse {
  status: string
  version: string
  documents: number
  chunks: number
  embedder: string
  llm: {
    primary?: string
    available?: string[]
    [key: string]: unknown
  }
}

export interface ErrorBody {
  code: string
  message: string
  details: Record<string, unknown>
}

export interface ErrorEnvelope {
  error: ErrorBody
}

export interface ValidationResult {
  passed: boolean
  citation_parse_ok?: boolean
  quote_match_ratio?: number
  unsupported_claim_ratio?: number
  injection_detected?: boolean
  reasons?: string[]
  support_method_counts?: Record<string, number>
  sentence_support?: Array<Record<string, string>>
}

export interface Citation {
  index: number
  chunk_id: string
  doc_id: string
  filename: string
  /** 1-based page number; null for flat formats such as TXT/MD/HTML. */
  page: number | null
  quote: string
  /**
   * Section heading. NOT part of the v1 Citation contract — the UI asks for
   * it in docs/UI.md but the backend model does not carry it. Rendered only
   * when a future API version supplies it.
   */
  section?: string | null
}

export interface QueryRequest {
  query: string
  top_k: number | null
  doc_ids: string[] | null
  stream: boolean
}

export interface QueryResponse {
  answer: string
  citations: Citation[]
  confidence: number
  abstained: boolean
  validation: ValidationResult
  trace_id: string
  latency_ms: number
  degraded: boolean
}

export type DocumentStatus = 'pending' | 'processing' | 'ready' | 'failed'

export interface DocumentMeta {
  doc_id: string
  filename: string
  sha256: string
  mime: string
  size_bytes: number
  pages: number
  chunks: number
  status: DocumentStatus
  created_at: string
  tags: string[]
}

export interface DocumentListResponse {
  items: DocumentMeta[]
  total: number
  limit: number
  offset: number
}

export interface Chunk {
  chunk_id: string
  doc_id: string
  text: string
  /** 1-based page number; null for flat formats such as TXT/MD/HTML. */
  page: number | null
  section: string | null
  chunk_index: number
  token_count: number
  metadata: Record<string, unknown>
}

export interface ChunkListResponse {
  items: Chunk[]
  total: number
}

export interface UploadResponse {
  document: DocumentMeta
  dedupe: boolean
  chunks: number
}

export interface DeleteResponse {
  deleted: boolean
  doc_id: string
}

export interface ProviderStatus {
  name: string
  available: boolean
  healthy: boolean
  cooldown_remaining_s: number
  failures: number
  successes: number
}

export interface SystemInfoResponse {
  app: string
  version: string
  environment: string
  /** Redacted settings: the upload limits and configured primary provider live here. */
  settings: {
    allowed_extensions?: string[]
    max_upload_mb?: number
    llm_primary?: string
    [key: string]: unknown
  }
  providers: ProviderStatus[]
  index: {
    chunks: number
    documents: number
    embedder: string
    fingerprint: string
  }
  storage: Record<string, unknown>
}

// --- Traces ----------------------------------------------------------------

export interface TraceSummary {
  trace_id: string
  query: string
  abstained: boolean
  confidence: number
  latency_ms: number
  provider: string | null
  model: string | null
  created_at: string
}

export interface TraceListResponse {
  items: TraceSummary[]
}

export interface TraceNodeSpan {
  duration_ms: number
  status: string
}

export interface TraceDetail {
  trace_id: string
  query: string
  answer: string
  citations: Citation[]
  validation: Partial<ValidationResult>
  /** node → { duration_ms, status }; currently also contains metric artefacts. */
  graph: Record<string, TraceNodeSpan>
  metrics: Record<string, unknown>
  created_at: string
}

/** Context carried from an answer into the trace drawer (the detail omits these). */
export interface TraceContext {
  provider: string | null
  model: string | null
  latency_ms: number | null
  confidence: number | null
}

// --- Evaluation ------------------------------------------------------------

export interface EvalRunRequest {
  name?: string
  limit?: number
  concurrency?: number
}

export interface EvalStartResponse {
  run_id: string
  status: string
  started_at: string
}

export interface EvalRunItem {
  run_id: string
  name: string
  dataset: string
  cases: number
  created_at: string
  duration_ms: number
  metrics: Record<string, unknown>
  /** Only in-flight jobs carry status; persisted rows have none. */
  status?: string | null
}

export interface EvalRunListResponse {
  items: EvalRunItem[]
}

export interface EvalCase {
  id: string
  query: string
  difficulty?: string
  answer?: string
  expected_answer?: string
  pass: boolean
  reason?: string
  error?: string | null
  abstained?: boolean
  expected_abstain?: boolean
  checks?: Record<string, boolean>
  cited_filenames?: string[]
  cited_chunk_ids?: string[]
  must_cite_filenames?: string[]
  provider?: string
  trace_id?: string
  latency_ms?: number
  retrieval_metrics_available?: boolean
  [key: string]: unknown
}

export type EvalRunStatus = 'running' | 'complete' | 'failed'

export interface EvalRunDetail {
  run_id: string
  status: EvalRunStatus | string
  name: string
  dataset: string
  cases: number
  created_at: string
  duration_ms: number
  metrics: Record<string, unknown>
  per_item: EvalCase[]
  error: string | null
}

export interface DatasetSummary {
  path: string
  cases: number
  by_difficulty: Record<string, number>
  by_tag: Record<string, number>
  by_document: Record<string, number>
  ids_sample: string[]
}

export interface MetricDefinition {
  description: string
  retrieval_level: boolean
}

export interface MetricDefinitionsResponse {
  definitions: Record<string, MetricDefinition>
}

export type Page = 'ask' | 'documents' | 'evaluation' | 'traces'
