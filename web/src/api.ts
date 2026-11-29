/**
 * Thin HTTP client for the Nexora v1 API.
 *
 * The SPA is served by Vite, which proxies `/api` and `/health` to the FastAPI
 * service, so all requests are same-origin. Every non-2xx response is decoded
 * into an ApiError using the uniform `{"error": {...}}` envelope from
 * docs/API.md; connection failures get a stable `connection_error` code.
 */

import type {
  ChunkListResponse,
  DatasetSummary,
  DeleteResponse,
  DocumentListResponse,
  DocumentMeta,
  DocumentStatus,
  ErrorEnvelope,
  EvalRunDetail,
  EvalRunListResponse,
  EvalRunRequest,
  EvalStartResponse,
  HealthResponse,
  MetricDefinitionsResponse,
  QueryRequest,
  QueryResponse,
  SystemInfoResponse,
  TraceDetail,
  TraceListResponse,
  UploadResponse,
} from './types'

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly details: Record<string, unknown>
  /** Parsed `Retry-After` (seconds) on 429 responses, when present. */
  readonly retryAfter: number | null

  constructor(
    status: number,
    code: string,
    message: string,
    details: Record<string, unknown> = {},
    retryAfter: number | null = null,
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.details = details
    this.retryAfter = retryAfter
  }
}

function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

async function readJson(response: Response): Promise<unknown> {
  if (response.status === 204) return {}
  try {
    return await response.json()
  } catch {
    return {}
  }
}

function parseRetryAfter(response: Response): number | null {
  const raw = response.headers.get('Retry-After')
  if (!raw) return null
  const seconds = Number(raw)
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : null
}

function apiErrorFrom(response: Response, payload: unknown): ApiError {
  const envelope = asRecord(payload).error as ErrorEnvelope['error'] | undefined
  const details = envelope && asRecord(envelope.details)
  const code = envelope?.code || `http_${response.status}`
  const message = envelope?.message || response.statusText || 'Request failed'
  return new ApiError(response.status, code, message, details ?? {}, parseRetryAfter(response))
}

const JSON_HEADERS: HeadersInit = {
  Accept: 'application/json',
  'Content-Type': 'application/json',
}

/**
 * Shared JSON transport for Phase 2 endpoints. GETs and POSTs both use the
 * uniform error envelope; a failed `fetch` becomes a connection error so the
 * pages never see a raw network exception.
 */
async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new ApiError(0, 'connection_error', 'The Nexora API could not be reached.')
  }
  const payload = await readJson(response)
  if (!response.ok) throw apiErrorFrom(response, payload)
  return payload as T
}

/** GET /health. A 503 is a valid (degraded) HealthResponse, not a failure. */
export async function getHealth(): Promise<{ data: HealthResponse; degraded: boolean }> {
  let response: Response
  try {
    response = await fetch('/health', { headers: { Accept: 'application/json' } })
  } catch {
    throw new ApiError(0, 'connection_error', 'The Nexora API could not be reached.')
  }
  const payload = asRecord(await readJson(response))
  if (!response.ok && response.status !== 503) {
    throw apiErrorFrom(response, payload)
  }
  const degraded = response.status === 503 || payload.status !== 'ok'
  return { data: payload as unknown as HealthResponse, degraded }
}

/** GET /api/v1/documents — used to populate the Ask document filter. */
export async function listDocuments(): Promise<DocumentMeta[]> {
  let response: Response
  try {
    response = await fetch('/api/v1/documents?limit=100', {
      headers: { Accept: 'application/json' },
    })
  } catch {
    throw new ApiError(0, 'connection_error', 'The Nexora API could not be reached.')
  }
  if (!response.ok) throw apiErrorFrom(response, await readJson(response))
  const payload = await readJson(response) as DocumentListResponse
  return Array.isArray(payload.items) ? payload.items : []
}

/** POST /api/v1/query — the complete, non-streaming answer payload. */
export async function postQuery(request: QueryRequest): Promise<QueryResponse> {
  let response: Response
  try {
    response = await fetch('/api/v1/query', {
      method: 'POST',
      headers: JSON_HEADERS,
      body: JSON.stringify(request),
    })
  } catch {
    throw new ApiError(0, 'connection_error', 'The Nexora API could not be reached.')
  }
  const payload = await readJson(response)
  if (!response.ok) throw apiErrorFrom(response, payload)
  return payload as QueryResponse
}

// --- Documents ------------------------------------------------------------

/** GET /api/v1/documents with paging and an optional status filter. */
export function listDocumentsPage(options: {
  limit?: number
  offset?: number
  status?: DocumentStatus
} = {}): Promise<DocumentListResponse> {
  const params = new URLSearchParams()
  params.set('limit', String(options.limit ?? 50))
  params.set('offset', String(options.offset ?? 0))
  if (options.status) params.set('status', options.status)
  return requestJson<DocumentListResponse>(`/api/v1/documents?${params.toString()}`, {
    headers: { Accept: 'application/json' },
  })
}

export function listChunks(
  docId: string,
  options: { limit?: number; offset?: number } = {},
): Promise<ChunkListResponse> {
  const params = new URLSearchParams()
  params.set('limit', String(options.limit ?? 50))
  params.set('offset', String(options.offset ?? 0))
  return requestJson<ChunkListResponse>(
    `/api/v1/documents/${encodeURIComponent(docId)}/chunks?${params.toString()}`,
    { headers: { Accept: 'application/json' } },
  )
}

export function deleteDocument(docId: string): Promise<DeleteResponse> {
  return requestJson<DeleteResponse>(`/api/v1/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
    headers: { Accept: 'application/json' },
  })
}

/** Parse the same error envelope from an XMLHttpRequest (uploads need progress). */
function xhrError(request: XMLHttpRequest): ApiError {
  let payload: unknown = {}
  try {
    payload = JSON.parse(request.responseText) as unknown
  } catch {
    // fall through to status-only error
  }
  const fakeResponse = {
    status: request.status,
    statusText: request.statusText,
    headers: { get: () => null },
  } as unknown as Response
  return apiErrorFrom(fakeResponse, payload)
}

/**
 * POST /api/v1/documents with an upload progress callback. `fetch` cannot
 * report upload progress, so uploads use XMLHttpRequest; the API still returns
 * the ordinary JSON envelope (200 on dedupe, 201 on a new document).
 */
export function uploadDocument(
  file: File,
  tags: string,
  onProgress: (percent: number) => void,
): Promise<UploadResponse> {
  return new Promise<UploadResponse>((resolve, reject) => {
    const request = new XMLHttpRequest()
    request.open('POST', '/api/v1/documents')
    request.setRequestHeader('Accept', 'application/json')
    if (request.upload) {
      request.upload.onprogress = (event) => {
        if (event.lengthComputable && event.total > 0) {
          onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)))
        }
      }
    }
    request.onload = () => {
      if (request.status >= 200 && request.status < 300) {
        onProgress(100)
        try {
          resolve(JSON.parse(request.responseText) as UploadResponse)
        } catch {
          reject(new ApiError(request.status, 'client_error', 'Could not parse the upload response.'))
        }
      } else {
        reject(xhrError(request))
      }
    }
    request.onerror = () => reject(new ApiError(0, 'connection_error', 'The Nexora API could not be reached.'))
    request.onabort = () => reject(new ApiError(0, 'client_error', 'Upload cancelled.'))
    const form = new FormData()
    form.append('file', file)
    form.append('tags', tags)
    request.send(form)
  })
}

// --- System ----------------------------------------------------------------

export function getSystemInfo(): Promise<SystemInfoResponse> {
  return requestJson<SystemInfoResponse>('/api/v1/system/info', {
    headers: { Accept: 'application/json' },
  })
}

// --- Traces ----------------------------------------------------------------

export function listTraces(options: { limit?: number; offset?: number } = {}): Promise<TraceListResponse> {
  const params = new URLSearchParams()
  params.set('limit', String(options.limit ?? 50))
  params.set('offset', String(options.offset ?? 0))
  return requestJson<TraceListResponse>(`/api/v1/traces?${params.toString()}`, {
    headers: { Accept: 'application/json' },
  })
}

export function getTrace(traceId: string): Promise<TraceDetail> {
  return requestJson<TraceDetail>(`/api/v1/traces/${encodeURIComponent(traceId)}`, {
    headers: { Accept: 'application/json' },
  })
}

// --- Evaluation ------------------------------------------------------------

export function startEvaluation(body: EvalRunRequest): Promise<EvalStartResponse> {
  return requestJson<EvalStartResponse>('/api/v1/evaluation/run', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  })
}

export function listEvalRuns(): Promise<EvalRunListResponse> {
  return requestJson<EvalRunListResponse>('/api/v1/evaluation/runs', {
    headers: { Accept: 'application/json' },
  })
}

export function getEvalRun(runId: string): Promise<EvalRunDetail> {
  return requestJson<EvalRunDetail>(`/api/v1/evaluation/runs/${encodeURIComponent(runId)}`, {
    headers: { Accept: 'application/json' },
  })
}

export function getDatasetSummary(): Promise<DatasetSummary> {
  return requestJson<DatasetSummary>('/api/v1/evaluation/dataset', {
    headers: { Accept: 'application/json' },
  })
}

export function getMetricDefinitions(): Promise<MetricDefinitionsResponse> {
  return requestJson<MetricDefinitionsResponse>('/api/v1/evaluation/metrics/definitions', {
    headers: { Accept: 'application/json' },
  })
}

export interface ErrorPresentation {
  title: string
  message: string
  hint?: string
}

/** Map an API error to calm, non-technical copy for the error card. */
export function describeError(error: ApiError): ErrorPresentation {
  const requestId =
    typeof error.details.request_id === 'string' ? error.details.request_id : undefined

  if (error.status === 422 || error.code === 'validation_error') {
    const errors = error.details.errors
    const first = Array.isArray(errors) ? asRecord(errors[0]).msg : undefined
    return {
      title: 'Invalid request',
      message: error.message,
      hint: typeof first === 'string' ? first : undefined,
    }
  }
  if (error.status === 429 || error.code === 'rate_limited') {
    return {
      title: 'Rate limited',
      message: error.message,
      hint:
        error.retryAfter !== null
          ? `Retry in about ${Math.ceil(error.retryAfter)}s.`
          : 'Wait a moment and try again.',
    }
  }
  if (error.status === 409) {
    return {
      title: 'Already running',
      message: error.message,
      hint: 'Only one evaluation may run at a time. Wait for the current run to finish.',
    }
  }
  if (error.status === 413 || error.code === 'payload_too_large') {
    const limit = error.details.limit_mb
    return {
      title: 'File too large',
      message: error.message,
      hint: typeof limit === 'number' ? `The API accepts files up to ${limit} MB.` : undefined,
    }
  }
  if (error.status === 415 || error.code === 'unsupported_file') {
    return {
      title: 'Unsupported file',
      message: error.message,
      hint: 'Check the extension and file contents against the allowed formats.',
    }
  }
  if (error.status === 404 || error.code === 'not_found') {
    return { title: 'Not found', message: error.message }
  }
  if (error.status >= 500 || error.code === 'internal_error') {
    return {
      title: 'Something went wrong on the server',
      message: error.message,
      hint: requestId ? `Reference: ${requestId}` : undefined,
    }
  }
  if (error.code === 'connection_error' || error.status === 0) {
    return {
      title: 'API unavailable',
      message: error.message,
      hint: 'Start the backend with `make dev`, then retry.',
    }
  }
  return { title: 'Request failed', message: error.message }
}
