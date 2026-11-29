import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileText,
  Info,
  Layers3,
  RefreshCw,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'

import {
  ApiError,
  deleteDocument,
  describeError,
  getSystemInfo,
  listChunks,
  listDocumentsPage,
  uploadDocument,
} from '../api'
import { Drawer } from '../components/Drawer'
import { ErrorAlert } from '../components/ErrorAlert'
import { SkeletonLine, SkeletonRows } from '../components/Skeleton'
import { StatusBadge, documentTone } from '../components/StatusBadge'
import { formatBytes, formatDate } from '../lib/format'
import type {
  Chunk,
  DocumentMeta,
  DocumentStatus,
  SystemInfoResponse,
} from '../types'

const PAGE_SIZE = 50
const CHUNK_PAGE_SIZE = 25
const DEFAULT_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md', '.html', '.htm']
const DEFAULT_MAX_MB = 25
const STATUSES: Array<DocumentStatus | ''> = ['', 'pending', 'processing', 'ready', 'failed']

interface UploadItem {
  id: number
  name: string
  size: number
  progress: number
  state: 'queued' | 'uploading' | 'done' | 'dedupe' | 'error' | 'invalid'
  message?: string
}

interface ChunkDrawerState {
  document: DocumentMeta
  items: Chunk[]
  total: number
  offset: number
  loading: boolean
  error: ApiError | null
}

interface DeleteState {
  document: DocumentMeta
  typed: string
  busy: boolean
  error: ApiError | null
}

function reason(error: ApiError): string {
  return describeError(error).message
}

export function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentMeta[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiError | null>(null)
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | ''>('')
  const [offset, setOffset] = useState(0)
  const [refreshNonce, setRefreshNonce] = useState(0)
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null)
  const [tags, setTags] = useState('')
  const [uploads, setUploads] = useState<UploadItem[]>([])
  const [dragActive, setDragActive] = useState(false)
  const [chunkDrawer, setChunkDrawer] = useState<ChunkDrawerState | null>(null)
  const [deleteState, setDeleteState] = useState<DeleteState | null>(null)
  const [notice, setNotice] = useState<{ tone: 'ok' | 'warn'; text: string } | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const uploadId = useRef(0)
  const pendingFiles = useRef(new Map<number, File>())

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listDocumentsPage({
        limit: PAGE_SIZE,
        offset,
        status: statusFilter || undefined,
      })
      setDocuments(response.items)
      setTotal(response.total)
      setError(null)
    } catch (cause) {
      setError(
        cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not load documents'),
      )
    } finally {
      setLoading(false)
    }
  }, [offset, statusFilter])

  useEffect(() => {
    void load()
  }, [load, refreshNonce])

  useEffect(() => {
    getSystemInfo()
      .then(setSystemInfo)
      .catch(() => {
        // Limits have safe defaults; the page stays usable when diagnostics fail.
      })
  }, [])

  const allowedExtensions = (
    systemInfo?.settings.allowed_extensions ?? DEFAULT_EXTENSIONS
  ).map((extension) => extension.toLowerCase())
  const maxBytes =
    (systemInfo?.settings.max_upload_mb ?? DEFAULT_MAX_MB) * 1024 * 1024

  const updateUpload = (id: number, patch: Partial<UploadItem>) => {
    setUploads((previous) =>
      previous.map((item) => (item.id === id ? { ...item, ...patch } : item)),
    )
  }

  const enqueueFiles = (files: FileList | File[]) => {
    const accepted: UploadItem[] = []
    const rejected: UploadItem[] = []
    for (const file of Array.from(files)) {
      const id = uploadId.current++
      const extension = file.name.includes('.')
        ? `.${file.name.split('.').pop() ?? ''}`.toLowerCase()
        : ''
      let message: string | undefined
      if (!allowedExtensions.includes(extension)) {
        message = `Unsupported extension${extension ? ` (${extension})` : ''}`
      } else if (file.size === 0) {
        message = 'The file is empty'
      } else if (file.size > maxBytes) {
        message = `Exceeds the ${systemInfo?.settings.max_upload_mb ?? DEFAULT_MAX_MB} MB limit`
      }
      const item: UploadItem = {
        id,
        name: file.name,
        size: file.size,
        progress: 0,
        state: message ? 'invalid' : 'queued',
        message,
      }
      if (message) rejected.push(item)
      else {
        pendingFiles.current.set(id, file)
        accepted.push(item)
      }
    }
    setUploads((previous) => [...previous, ...rejected, ...accepted])
    setNotice(
      rejected.length > 0
        ? {
            tone: 'warn',
            text: `${rejected.length} file${rejected.length === 1 ? '' : 's'} skipped: ${rejected
              .map((item) => `${item.name} (${item.message})`)
              .join('; ')}`,
          }
        : null,
    )

    // Sequential uploads respect the API's per-IP rate limit and keep progress
    // bars honest about which file is actually being sent.
    void (async () => {
      for (const item of accepted) {
        const file = pendingFiles.current.get(item.id)
        pendingFiles.current.delete(item.id)
        if (!file) continue
        updateUpload(item.id, { state: 'uploading', progress: 0 })
        try {
          const result = await uploadDocument(file, tags, (progress) =>
            updateUpload(item.id, { progress }),
          )
          updateUpload(item.id, {
            state: result.dedupe ? 'dedupe' : 'done',
            progress: 100,
            message: result.dedupe
              ? 'Already indexed — no new chunks were created'
              : `${result.chunks} ${result.chunks === 1 ? 'chunk' : 'chunks'} indexed`,
          })
          if (result.dedupe) {
            setNotice({ tone: 'warn', text: `${item.name} was already indexed (identical digest).` })
          } else {
            setNotice({ tone: 'ok', text: `${item.name} indexed with ${result.chunks} chunks.` })
            setOffset(0)
          }
          setRefreshNonce((value) => value + 1)
        } catch (cause) {
          const apiError =
            cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Upload failed')
          updateUpload(item.id, { state: 'error', message: reason(apiError) })
        }
      }
    })()
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragActive(false)
    if (event.dataTransfer.files.length > 0) enqueueFiles(event.dataTransfer.files)
  }

  const openChunks = async (document: DocumentMeta) => {
    setChunkDrawer({
      document,
      items: [],
      total: document.chunks,
      offset: 0,
      loading: true,
      error: null,
    })
    try {
      const response = await listChunks(document.doc_id, { limit: CHUNK_PAGE_SIZE, offset: 0 })
      setChunkDrawer({
        document,
        items: response.items,
        total: response.total,
        offset: 0,
        loading: false,
        error: null,
      })
    } catch (cause) {
      setChunkDrawer({
        document,
        items: [],
        total: document.chunks,
        offset: 0,
        loading: false,
        error: cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not load chunks'),
      })
    }
  }

  const loadChunkPage = async (nextOffset: number) => {
    if (!chunkDrawer) return
    setChunkDrawer({ ...chunkDrawer, offset: nextOffset, loading: true, error: null })
    try {
      const response = await listChunks(chunkDrawer.document.doc_id, {
        limit: CHUNK_PAGE_SIZE,
        offset: nextOffset,
      })
      setChunkDrawer((previous) =>
        previous ? { ...previous, items: response.items, total: response.total, loading: false } : null,
      )
    } catch (cause) {
      setChunkDrawer((previous) =>
        previous
          ? {
              ...previous,
              loading: false,
              error:
                cause instanceof ApiError
                  ? cause
                  : new ApiError(0, 'client_error', 'Could not load chunks'),
            }
          : null,
      )
    }
  }

  const confirmDelete = async () => {
    if (!deleteState || deleteState.typed !== deleteState.document.filename) return
    setDeleteState({ ...deleteState, busy: true, error: null })
    try {
      await deleteDocument(deleteState.document.doc_id)
      setDeleteState(null)
      setNotice({ tone: 'ok', text: `${deleteState.document.filename} deleted.` })
      setChunkDrawer(null)
      setRefreshNonce((value) => value + 1)
    } catch (cause) {
      setDeleteState({
        ...deleteState,
        busy: false,
        error:
          cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Delete failed'),
      })
    }
  }

  const activeUploads = uploads.filter(
    (item) => item.state === 'queued' || item.state === 'uploading',
  )
  const from = total === 0 ? 0 : offset + 1
  const to = Math.min(offset + PAGE_SIZE, total)

  return (
    <div className="px-4 py-6 sm:px-6 sm:py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Upload */}
        <section aria-labelledby="upload-heading" className="rounded-2xl border border-border bg-panel p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="upload-heading" className="text-sm font-semibold text-text">
                Add documents
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-muted">
                Drag files here or choose them manually. Allowed:{' '}
                <span className="font-mono text-text/80">{allowedExtensions.join(' ')}</span> · up to{' '}
                {systemInfo?.settings.max_upload_mb ?? DEFAULT_MAX_MB} MB each.
              </p>
            </div>
            <input
              ref={fileInput}
              type="file"
              multiple
              accept={allowedExtensions.join(',')}
              aria-label="Choose documents to upload"
              className="sr-only"
              onChange={(event) => {
                if (event.target.files?.length) enqueueFiles(event.target.files)
                event.target.value = ''
              }}
            />
            <button
              type="button"
              onClick={() => fileInput.current?.click()}
              className="flex items-center gap-2 rounded-lg bg-accent px-3 py-2 text-xs font-medium text-bg transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
            >
              <UploadCloud size={14} strokeWidth={2} />
              Choose files
            </button>
          </div>

          <div
            onDragEnter={(event) => {
              event.preventDefault()
              setDragActive(true)
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => {
              event.preventDefault()
              if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragActive(false)
            }}
            onDrop={onDrop}
            className={`mt-4 rounded-xl border border-dashed px-4 py-7 text-center transition-colors ${
              dragActive ? 'border-accent bg-accent/[0.06]' : 'border-border bg-raised/40'
            }`}
          >
            <UploadCloud
              size={22}
              strokeWidth={1.6}
              className={`mx-auto ${dragActive ? 'text-accent' : 'text-muted'}`}
            />
            <p className="mt-2 text-xs text-text/90">
              {dragActive ? 'Release to queue uploads' : 'Drop files anywhere in this area'}
            </p>
            <p className="mt-1 text-[11px] text-muted">
              Files are validated by extension and content before indexing.
            </p>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <label htmlFor="doc-tags" className="text-xs text-muted">
              Tags
            </label>
            <input
              id="doc-tags"
              type="text"
              value={tags}
              onChange={(event) => setTags(event.target.value)}
              placeholder="policy, hr"
              aria-describedby="doc-tags-help"
              className="min-w-0 flex-1 rounded-lg border border-border bg-raised px-3 py-2 text-xs text-text placeholder:text-muted/70 focus:border-accent/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 sm:max-w-sm"
            />
            <span id="doc-tags-help" className="text-[11px] text-muted">
              Comma-separated, applied to every file below
            </span>
          </div>

          {notice && (
            <div
              role="status"
              className={`mt-4 flex items-start gap-2 rounded-lg border px-3 py-2.5 text-xs ${
                notice.tone === 'warn'
                  ? 'border-warning/30 bg-warning/[0.07] text-warning'
                  : 'border-accent/30 bg-accent/[0.07] text-accent'
              }`}
            >
              {notice.tone === 'warn' ? (
                <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              ) : (
                <CheckCircle2 size={14} className="mt-0.5 shrink-0" />
              )}
              <span className="min-w-0 break-words">{notice.text}</span>
              <button
                type="button"
                onClick={() => setNotice(null)}
                aria-label="Dismiss notice"
                className="ml-auto shrink-0 rounded p-0.5 hover:opacity-70"
              >
                <X size={13} />
              </button>
            </div>
          )}

          {uploads.length > 0 && (
            <ul className="mt-4 space-y-2" aria-label="Upload queue">
              {uploads.map((item) => (
                <li
                  key={item.id}
                  className="rounded-lg border border-border bg-raised/50 px-3 py-2.5"
                >
                  <div className="flex items-center gap-2 text-xs">
                    <FileText size={13} className="shrink-0 text-muted" />
                    <span className="min-w-0 flex-1 truncate text-text/90" title={item.name}>
                      {item.name}
                    </span>
                    <span className="shrink-0 font-mono text-[10px] text-muted">
                      {formatBytes(item.size)}
                    </span>
                    <StatusBadge
                      label={
                        {
                          queued: 'Queued',
                          uploading: 'Uploading',
                          done: 'Indexed',
                          dedupe: 'Duplicate',
                          error: 'Failed',
                          invalid: 'Skipped',
                        }[item.state]
                      }
                      tone={
                        item.state === 'done'
                          ? 'accent'
                          : item.state === 'dedupe'
                            ? 'warning'
                            : item.state === 'error' || item.state === 'invalid'
                              ? 'danger'
                              : 'info'
                      }
                    />
                  </div>
                  {item.state === 'uploading' && (
                    <div
                      role="progressbar"
                      aria-label={`Uploading ${item.name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={item.progress}
                      className="mt-2 h-1.5 overflow-hidden rounded-full bg-border"
                    >
                      <div
                        className="h-full rounded-full bg-accent transition-[width] duration-150"
                        style={{ width: `${item.progress}%` }}
                      />
                    </div>
                  )}
                  {item.message && (
                    <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{item.message}</p>
                  )}
                </li>
              ))}
            </ul>
          )}
          {activeUploads.length > 0 && (
            <p className="mt-2 text-[11px] text-muted">
              {activeUploads.length} file{activeUploads.length === 1 ? '' : 's'} still in progress.
            </p>
          )}
        </section>

        {/* Document list */}
        <section aria-labelledby="documents-heading" className="rounded-2xl border border-border bg-panel">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-4">
            <div>
              <h2 id="documents-heading" className="text-sm font-semibold text-text">
                Indexed documents
              </h2>
              <p className="mt-0.5 text-xs text-muted">
                {total} {total === 1 ? 'document' : 'documents'} in the corpus
              </p>
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="status-filter" className="sr-only">
                Filter by status
              </label>
              <select
                id="status-filter"
                value={statusFilter}
                onChange={(event) => {
                  setOffset(0)
                  setStatusFilter(event.target.value as DocumentStatus | '')
                }}
                className="rounded-lg border border-border bg-raised px-2.5 py-2 text-xs text-text focus:border-accent/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
              >
                {STATUSES.map((status) => (
                  <option key={status || 'all'} value={status}>
                    {status ? status[0].toUpperCase() + status.slice(1) : 'All statuses'}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setRefreshNonce((value) => value + 1)}
                aria-label="Refresh documents"
                className="rounded-lg border border-border bg-raised p-2 text-muted transition-colors hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
              >
                <RefreshCw size={14} strokeWidth={1.8} />
              </button>
            </div>
          </div>

          <div className="px-5 py-4">
            {error && (
              <div className="space-y-3">
                <ErrorAlert error={error} />
                <button
                  type="button"
                  onClick={() => setRefreshNonce((value) => value + 1)}
                  className="rounded-lg border border-border bg-raised px-3 py-1.5 text-xs text-text hover:bg-raised/70 focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  Retry
                </button>
              </div>
            )}

            {!error && loading && <SkeletonRows rows={5} />}

            {!error && !loading && documents.length === 0 && (
              <div className="rounded-xl border border-border bg-raised/40 px-4 py-8 text-center">
                <FileText size={22} strokeWidth={1.6} className="mx-auto text-muted" />
                <p className="mt-2 text-sm font-medium text-text">
                  {statusFilter ? `No ${statusFilter} documents` : 'No documents yet'}
                </p>
                <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-muted">
                  Upload a file above, or seed a demo corpus with{' '}
                  <code className="font-mono text-accent">make demo</code>.
                </p>
              </div>
            )}

            {!error && !loading && documents.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[720px] text-left text-xs">
                  <caption className="sr-only">Indexed documents</caption>
                  <thead>
                    <tr className="border-b border-border text-[10px] uppercase tracking-wide text-muted">
                      <th scope="col" className="px-3 py-2 font-medium">Filename</th>
                      <th scope="col" className="px-3 py-2 font-medium">Type</th>
                      <th scope="col" className="px-3 py-2 font-medium">Size</th>
                      <th scope="col" className="px-3 py-2 font-medium">Status</th>
                      <th scope="col" className="px-3 py-2 font-medium">Chunks</th>
                      <th scope="col" className="px-3 py-2 font-medium">Created</th>
                      <th scope="col" className="px-3 py-2 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {documents.map((document) => (
                      <tr
                        key={document.doc_id}
                        className="border-b border-border/60 last:border-0 hover:bg-raised/30"
                      >
                        <td className="max-w-[260px] px-3 py-3">
                          <div className="truncate font-medium text-text" title={document.filename}>
                            {document.filename}
                          </div>
                          {document.tags.length > 0 && (
                            <div className="mt-1 flex flex-wrap gap-1">
                              {document.tags.map((tag) => (
                                <span
                                  key={tag}
                                  className="rounded border border-border bg-raised/70 px-1.5 py-0.5 text-[10px] text-muted"
                                >
                                  {tag}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td className="px-3 py-3 text-muted">
                          {document.mime || <span className="text-muted/60">—</span>}
                        </td>
                        <td className="px-3 py-3 font-mono tabular-nums text-text/80">
                          {formatBytes(document.size_bytes)}
                        </td>
                        <td className="px-3 py-3">
                          <StatusBadge
                            label={document.status}
                            tone={documentTone(document.status)}
                            title={`${document.pages} pages`}
                          />
                        </td>
                        <td className="px-3 py-3 font-mono tabular-nums text-text/80">
                          {document.chunks}
                        </td>
                        <td className="px-3 py-3 text-muted">{formatDate(document.created_at)}</td>
                        <td className="px-3 py-3">
                          <div className="flex items-center justify-end gap-1.5">
                            <button
                              type="button"
                              onClick={() => void openChunks(document)}
                              aria-label={`View chunks of ${document.filename}`}
                              className="flex items-center gap-1 rounded-md border border-border bg-raised/60 px-2 py-1.5 text-[11px] text-muted transition-colors hover:border-accent/40 hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                            >
                              <Layers3 size={12} strokeWidth={1.8} />
                              Chunks
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setDeleteState({ document, typed: '', busy: false, error: null })
                              }
                              aria-label={`Delete ${document.filename}`}
                              className="flex items-center gap-1 rounded-md border border-border bg-raised/60 px-2 py-1.5 text-[11px] text-muted transition-colors hover:border-danger/40 hover:text-danger focus-visible:ring-2 focus-visible:ring-accent/60"
                            >
                              <Trash2 size={12} strokeWidth={1.8} />
                              Delete
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {!error && !loading && total > PAGE_SIZE && (
              <div className="mt-4 flex items-center justify-between gap-3 border-t border-border pt-3 text-xs text-muted">
                <span>
                  {from}–{to} of {total}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                    disabled={offset === 0}
                    aria-label="Previous documents"
                    className="rounded-md border border-border bg-raised px-2 py-1.5 disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    <ChevronLeft size={14} />
                  </button>
                  <button
                    type="button"
                    onClick={() => setOffset(offset + PAGE_SIZE)}
                    disabled={to >= total}
                    aria-label="Next documents"
                    className="rounded-md border border-border bg-raised px-2 py-1.5 disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {chunkDrawer && (
        <Drawer
          title="Document chunks"
          subtitle={chunkDrawer.document.filename}
          onClose={() => setChunkDrawer(null)}
        >
          <div className="space-y-3">
            <div className="flex items-center gap-2 text-xs text-muted">
              <Info size={13} strokeWidth={1.8} />
              {chunkDrawer.total} {chunkDrawer.total === 1 ? 'chunk' : 'chunks'} stored for this document
            </div>
            {chunkDrawer.error && <ErrorAlert error={chunkDrawer.error} />}
            {chunkDrawer.loading ? (
              <div className="space-y-2" role="status" aria-label="Loading chunks">
                {Array.from({ length: 4 }, (_, index) => (
                  <div key={index} className="rounded-xl border border-border bg-raised/40 p-3">
                    <SkeletonLine className="w-1/3" />
                    <div className="mt-3 space-y-2">
                      <SkeletonLine className="w-full" />
                      <SkeletonLine className="w-4/5" />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              chunkDrawer.items.map((chunk) => (
                <article
                  key={chunk.chunk_id}
                  className="rounded-xl border border-border bg-raised/40 p-3.5"
                >
                  <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-muted">
                    <span className="rounded border border-border bg-panel px-1.5 py-0.5 font-mono">
                      #{chunk.chunk_index}
                    </span>
                    {chunk.page !== null && chunk.page !== undefined && (
                      <span className="rounded border border-border bg-panel px-1.5 py-0.5">
                        page {chunk.page}
                      </span>
                    )}
                    {chunk.section && (
                      <span className="rounded border border-border bg-panel px-1.5 py-0.5">
                        {chunk.section}
                      </span>
                    )}
                    <span className="ml-auto font-mono">{chunk.token_count} tokens</span>
                  </div>
                  <p className="mt-2.5 whitespace-pre-wrap text-[13px] leading-relaxed text-text/85">
                    {chunk.text || 'No text stored.'}
                  </p>
                </article>
              ))
            )}
            {!chunkDrawer.loading && chunkDrawer.items.length === 0 && !chunkDrawer.error && (
              <p className="rounded-xl border border-border bg-raised/40 p-4 text-center text-xs text-muted">
                This document has no chunks.
              </p>
            )}
            {chunkDrawer.total > CHUNK_PAGE_SIZE && (
              <div className="flex items-center justify-between gap-2 border-t border-border pt-3 text-xs text-muted">
                <span>
                  {chunkDrawer.offset + 1}–{Math.min(chunkDrawer.offset + CHUNK_PAGE_SIZE, chunkDrawer.total)} of{' '}
                  {chunkDrawer.total}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={chunkDrawer.offset === 0 || chunkDrawer.loading}
                    onClick={() => void loadChunkPage(Math.max(0, chunkDrawer.offset - CHUNK_PAGE_SIZE))}
                    aria-label="Previous chunks"
                    className="rounded-md border border-border bg-raised px-2 py-1.5 disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    <ChevronLeft size={14} />
                  </button>
                  <button
                    type="button"
                    disabled={
                      chunkDrawer.offset + CHUNK_PAGE_SIZE >= chunkDrawer.total || chunkDrawer.loading
                    }
                    onClick={() => void loadChunkPage(chunkDrawer.offset + CHUNK_PAGE_SIZE)}
                    aria-label="Next chunks"
                    className="rounded-md border border-border bg-raised px-2 py-1.5 disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            )}
          </div>
        </Drawer>
      )}

      {deleteState && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <button
            type="button"
            aria-label="Cancel deletion"
            onClick={() => setDeleteState(null)}
            className="absolute inset-0 bg-black/60"
          />
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="delete-title"
            className="relative w-full max-w-md rounded-2xl border border-border bg-panel p-5 shadow-2xl"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-danger/30 bg-danger/10 text-danger">
              <Trash2 size={16} strokeWidth={1.8} />
            </div>
            <h2 id="delete-title" className="mt-3 text-sm font-semibold text-text">
              Delete this document?
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              This removes the file and its chunks from the index. Type{' '}
              <strong className="font-mono text-text">{deleteState.document.filename}</strong> to
              confirm.
            </p>
            <label htmlFor="delete-confirm" className="sr-only">
              Type the filename to confirm deletion
            </label>
            <input
              id="delete-confirm"
              type="text"
              value={deleteState.typed}
              onChange={(event) =>
                setDeleteState({ ...deleteState, typed: event.target.value, error: null })
              }
              autoComplete="off"
              aria-describedby="delete-confirm-help"
              className="mt-3 w-full rounded-lg border border-border bg-raised px-3 py-2 font-mono text-xs text-text placeholder:text-muted/60 focus:border-danger/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-danger/50"
              placeholder={deleteState.document.filename}
            />
            <p id="delete-confirm-help" className="mt-1.5 text-[11px] text-muted">
              The name must match exactly, including the extension.
            </p>
            {deleteState.error && (
              <div className="mt-3">
                <ErrorAlert error={deleteState.error} />
              </div>
            )}
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteState(null)}
                className="rounded-lg border border-border bg-raised px-3 py-2 text-xs text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void confirmDelete()}
                disabled={deleteState.typed !== deleteState.document.filename || deleteState.busy}
                className="rounded-lg bg-danger px-3 py-2 text-xs font-medium text-bg transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-danger/60"
              >
                {deleteState.busy ? 'Deleting…' : 'Delete document'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
