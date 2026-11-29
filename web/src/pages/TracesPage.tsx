import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Cpu,
  FileText,
  GitBranch,
  RefreshCw,
  Repeat2,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { ApiError, getTrace, listTraces } from '../api'
import { Drawer } from '../components/Drawer'
import { ErrorAlert } from '../components/ErrorAlert'
import { SkeletonLine, SkeletonRows } from '../components/Skeleton'
import { StatusBadge } from '../components/StatusBadge'
import { excerpt, formatDate, formatMetric, formatMs } from '../lib/format'
import type { TraceContext, TraceDetail, TraceSummary } from '../types'

const PAGE_SIZE = 50
/** Metric keys merged into `graph` by the API are not real node spans. */
const NODE_NAMES = [
  'parse_query',
  'retrieve',
  'screen_passages',
  'grade',
  'rewrite',
  'build_context',
  'generate',
  'validate_citations',
  'repair',
  'abstain',
  'finalize',
]

interface ActiveTrace {
  id: string
  detail: TraceDetail | null
  loading: boolean
  error: ApiError | null
  context?: TraceContext
}

interface TracesPageProps {
  focus: TraceContext & { traceId: string }
  onFocusHandled: () => void
}

function llmInfo(detail: TraceDetail | null): TraceContext {
  const llm = detail?.metrics?.llm
  if (typeof llm !== 'object' || llm === null) {
    return { provider: null, model: null, latency_ms: null, confidence: null }
  }
  const record = llm as Record<string, unknown>
  return {
    provider: typeof record.provider === 'string' ? record.provider : null,
    model: typeof record.model === 'string' ? record.model : null,
    latency_ms: typeof record.latency_ms === 'number' ? record.latency_ms : null,
    confidence: null,
  }
}

export function TracesPage({ focus, onFocusHandled }: TracesPageProps) {
  const [traces, setTraces] = useState<TraceSummary[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiError | null>(null)
  const [refreshNonce, setRefreshNonce] = useState(0)
  const [active, setActive] = useState<ActiveTrace | null>(null)
  const mounted = useRef(true)
  const handledFocus = useRef<string | null>(null)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listTraces({ limit: PAGE_SIZE, offset })
      setTraces(response.items)
      setTotal(response.items.length === PAGE_SIZE ? offset + PAGE_SIZE + 1 : offset + response.items.length)
      setError(null)
    } catch (cause) {
      setError(
        cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not load traces'),
      )
    } finally {
      setLoading(false)
    }
  }, [offset])

  useEffect(() => {
    void load()
  }, [load, refreshNonce])

  // A trace id from an answer opens the drawer directly, without waiting for
  // the list request or requiring the user to find the row first.
  useEffect(() => {
    if (!focus.traceId) {
      handledFocus.current = null
      return
    }
    const traceId = focus.traceId
    if (handledFocus.current === traceId) return
    handledFocus.current = traceId
    const context: TraceContext = {
      provider: focus.provider,
      model: focus.model,
      latency_ms: focus.latency_ms,
      confidence: focus.confidence,
    }
    setActive({ id: traceId, detail: null, loading: true, error: null, context })
    onFocusHandled()
    // Do not cancel on the focus reset: that state update is what tells App the
    // request was consumed, and cancelling here would strand the drawer in a
    // permanent loading state.
    getTrace(traceId)
      .then((detail) => {
        if (!mounted.current) return
        setActive((previous) =>
          previous?.id === traceId ? { ...previous, detail, loading: false } : previous,
        )
      })
      .catch((cause: unknown) => {
        if (!mounted.current) return
        setActive((previous) =>
          previous?.id === traceId
            ? {
                ...previous,
                loading: false,
                error:
                  cause instanceof ApiError
                    ? cause
                    : new ApiError(0, 'client_error', 'Could not load trace'),
              }
            : previous,
        )
      })
  }, [focus, onFocusHandled])

  const openTrace = async (summary: TraceSummary) => {
    setActive({
      id: summary.trace_id,
      detail: null,
      loading: true,
      error: null,
      context: {
        provider: summary.provider,
        model: summary.model,
        latency_ms: summary.latency_ms,
        confidence: summary.confidence,
      },
    })
    try {
      const detail = await getTrace(summary.trace_id)
      setActive((previous) =>
        previous?.id === summary.trace_id ? { ...previous, detail, loading: false } : previous,
      )
    } catch (cause) {
      setActive((previous) =>
        previous?.id === summary.trace_id
          ? {
              ...previous,
              loading: false,
              error:
                cause instanceof ApiError
                  ? cause
                  : new ApiError(0, 'client_error', 'Could not load trace'),
            }
          : previous,
      )
    }
  }

  const summary = active ? traces.find((item) => item.trace_id === active.id) : undefined
  const detail = active?.detail ?? null
  const embedded = llmInfo(detail)
  const provider =
    active?.context?.provider ?? summary?.provider ?? embedded.provider ?? null
  const model = active?.context?.model ?? summary?.model ?? embedded.model ?? null
  const latency =
    active?.context?.latency_ms ?? summary?.latency_ms ?? embedded.latency_ms ?? null
  const loopValue = detail?.metrics?.retrieval_loop
  const loops = typeof loopValue === 'number' ? loopValue : null
  const reasons = Array.isArray(detail?.validation?.reasons) ? detail?.validation?.reasons ?? [] : []
  const injection = detail?.validation?.injection_detected === true
  const chartData = NODE_NAMES.filter((name) => detail?.graph?.[name]).map((name) => ({
    name,
    duration_ms: Math.max(0, Number(detail?.graph?.[name]?.duration_ms ?? 0)),
    status: detail?.graph?.[name]?.status ?? 'ok',
  }))
  const from = total === 0 ? 0 : offset + 1
  const to = Math.min(offset + PAGE_SIZE, total)

  return (
    <div className="px-4 py-6 sm:px-6 sm:py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        <section aria-labelledby="traces-heading" className="rounded-2xl border border-border bg-panel">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-4">
            <div>
              <h2 id="traces-heading" className="text-sm font-semibold text-text">
                Query traces
              </h2>
              <p className="mt-0.5 text-xs text-muted">
                Recent answers, their providers and node-level timings
              </p>
            </div>
            <button
              type="button"
              onClick={() => setRefreshNonce((value) => value + 1)}
              aria-label="Refresh traces"
              className="rounded-lg border border-border bg-raised p-2 text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              <RefreshCw size={14} strokeWidth={1.8} />
            </button>
          </div>
          <div className="px-5 py-4">
            {error && (
              <div className="space-y-3">
                <ErrorAlert error={error} />
                <button
                  type="button"
                  onClick={() => setRefreshNonce((value) => value + 1)}
                  className="rounded-lg border border-border bg-raised px-3 py-1.5 text-xs text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  Retry
                </button>
              </div>
            )}
            {!error && loading && <SkeletonRows rows={5} />}
            {!error && !loading && traces.length === 0 && (
              <div className="rounded-xl border border-border bg-raised/40 px-4 py-8 text-center">
                <Activity size={22} strokeWidth={1.6} className="mx-auto text-muted" />
                <p className="mt-2 text-sm font-medium text-text">No traces recorded yet</p>
                <p className="mt-1 text-xs text-muted">
                  Ask a question on the Ask page and its execution trace will appear here.
                </p>
              </div>
            )}
            {!error && !loading && traces.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[760px] text-left text-xs">
                  <caption className="sr-only">Recent query traces</caption>
                  <thead>
                    <tr className="border-b border-border text-[10px] uppercase tracking-wide text-muted">
                      <th scope="col" className="px-3 py-2 font-medium">Query</th>
                      <th scope="col" className="px-3 py-2 font-medium">Outcome</th>
                      <th scope="col" className="px-3 py-2 font-medium">Provider</th>
                      <th scope="col" className="px-3 py-2 font-medium">Confidence</th>
                      <th scope="col" className="px-3 py-2 font-medium">Latency</th>
                      <th scope="col" className="px-3 py-2 font-medium">Created</th>
                      <th scope="col" className="px-3 py-2 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {traces.map((trace) => (
                      <tr
                        key={trace.trace_id}
                        className="border-b border-border/60 last:border-0 hover:bg-raised/30"
                      >
                        <td className="max-w-[300px] px-3 py-3">
                          <div className="nx-cell-clamp text-text/90" title={trace.query}>
                            {trace.query || '—'}
                          </div>
                          <div className="mt-0.5 truncate font-mono text-[10px] text-muted" title={trace.trace_id}>
                            {trace.trace_id}
                          </div>
                        </td>
                        <td className="px-3 py-3">
                          <StatusBadge
                            label={trace.abstained ? 'abstained' : 'answered'}
                            tone={trace.abstained ? 'warning' : 'accent'}
                          />
                        </td>
                        <td className="px-3 py-3 text-muted">
                          {trace.provider ?? '—'}
                          {trace.model && (
                            <span className="mt-0.5 block truncate text-[10px] text-muted/70" title={trace.model}>
                              {trace.model}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-3 font-mono tabular-nums text-text/80">
                          {formatMetric(trace.confidence)}
                        </td>
                        <td className="px-3 py-3 font-mono tabular-nums text-text/80">
                          {formatMs(trace.latency_ms)}
                        </td>
                        <td className="px-3 py-3 text-muted">{formatDate(trace.created_at)}</td>
                        <td className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => void openTrace(trace)}
                            aria-label={`Inspect trace ${trace.trace_id}`}
                            className="rounded-md border border-border bg-raised/60 px-2 py-1.5 text-[11px] text-muted transition-colors hover:border-accent/40 hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                          >
                            Inspect
                          </button>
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
                  {from}–{to} of {total}+
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                    aria-label="Previous traces"
                    className="rounded-md border border-border bg-raised px-2 py-1.5 disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    <ChevronLeft size={14} />
                  </button>
                  <button
                    type="button"
                    disabled={traces.length < PAGE_SIZE}
                    onClick={() => setOffset(offset + PAGE_SIZE)}
                    aria-label="Next traces"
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

      {active && (
        <Drawer
          wide
          title="Trace detail"
          subtitle={active.id}
          onClose={() => setActive(null)}
        >
          <div className="space-y-5">
            {active.error && <ErrorAlert error={active.error} />}
            {active.loading && (
              <div className="space-y-4" role="status" aria-label="Loading trace">
                <div className="grid gap-3 sm:grid-cols-3">
                  {Array.from({ length: 6 }, (_, index) => (
                    <div key={index} className="rounded-xl border border-border bg-raised/40 p-3">
                      <SkeletonLine className="w-2/3" />
                    </div>
                  ))}
                </div>
                <div className="h-52 rounded-xl border border-border bg-raised/40" />
                <SkeletonLine className="w-1/2" />
              </div>
            )}
            {detail && (
              <>
                <div className="grid gap-2.5 sm:grid-cols-3">
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wide text-muted">
                      <Cpu size={11} /> Provider
                    </div>
                    <div className="mt-1 truncate text-xs text-text">{provider ?? '—'}</div>
                    {model && <div className="truncate text-[10px] text-muted">{model}</div>}
                  </div>
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wide text-muted">
                      <Clock3 size={11} /> Latency
                    </div>
                    <div className="mt-1 font-mono text-xs text-text">{formatMs(latency)}</div>
                  </div>
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wide text-muted">
                      <Repeat2 size={11} /> Retrieval loops
                    </div>
                    <div className="mt-1 font-mono text-xs text-text">{loops ?? '—'}</div>
                  </div>
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Outcome</div>
                    <div className="mt-1.5">
                      <StatusBadge
                        label={detail.validation?.passed ? 'validated' : 'not validated'}
                        tone={detail.validation?.passed ? 'accent' : 'warning'}
                      />
                    </div>
                  </div>
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Confidence</div>
                    <div className="mt-1 font-mono text-xs text-text">
                      {formatMetric(active?.context?.confidence ?? summary?.confidence ?? null)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-border bg-raised/50 p-3">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Created</div>
                    <div className="mt-1 text-xs text-text">{formatDate(detail.created_at)}</div>
                  </div>
                </div>

                <section aria-labelledby="node-timings-heading">
                  <h3 id="node-timings-heading" className="text-xs font-semibold text-text">
                    Node span timings
                  </h3>
                  {chartData.length === 0 ? (
                    <p className="mt-2 rounded-xl border border-border bg-raised/40 p-3 text-xs text-muted">
                      No node spans were persisted for this trace.
                    </p>
                  ) : (
                    <div className="mt-2 rounded-xl border border-border bg-raised/30 p-3">
                      <ResponsiveContainer
                        width="100%"
                        height={Math.max(190, chartData.length * 30)}
                      >
                        <BarChart
                          data={chartData}
                          layout="vertical"
                          margin={{ top: 4, right: 14, bottom: 4, left: 4 }}
                        >
                          <CartesianGrid stroke="#1F2A3A" horizontal={false} />
                          <XAxis
                            type="number"
                            tick={{ fill: '#8A97A8', fontSize: 10 }}
                            tickLine={false}
                            axisLine={{ stroke: '#1F2A3A' }}
                            unit="ms"
                          />
                          <YAxis
                            type="category"
                            dataKey="name"
                            width={120}
                            tick={{ fill: '#8A97A8', fontSize: 10 }}
                            tickLine={false}
                            axisLine={false}
                          />
                          <Tooltip
                            contentStyle={{
                              background: '#111826',
                              border: '1px solid #1F2A3A',
                              borderRadius: 8,
                              color: '#E6EDF7',
                              fontSize: 11,
                            }}
                          />
                          <Bar dataKey="duration_ms" fill="#2DD4BF" radius={[0, 4, 4, 0]} barSize={12} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                  <p className="mt-2 flex items-start gap-1.5 text-[10px] leading-relaxed text-muted">
                    <GitBranch size={11} className="mt-0.5 shrink-0" />
                    Only real graph nodes are charted; scalar metrics such as token counts are
                    excluded even though the API merges them into `graph`.
                  </p>
                </section>

                <section aria-labelledby="validation-heading">
                  <h3 id="validation-heading" className="text-xs font-semibold text-text">
                    Validation
                  </h3>
                  <div className="mt-2 rounded-xl border border-border bg-raised/40 p-3">
                    {reasons.length === 0 && !injection ? (
                      <p className="text-xs text-muted">No validation notes.</p>
                    ) : (
                      <ul className="space-y-1.5 text-xs leading-relaxed text-muted">
                        {reasons.map((reason, index) => (
                          <li key={index} className="flex items-start gap-2">
                            <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-muted" />
                            {reason}
                          </li>
                        ))}
                        {injection && (
                          <li className="flex items-start gap-2 text-warning">
                            <AlertTriangle size={12} className="mt-0.5 shrink-0" />
                            Prompt injection was detected in this query.
                          </li>
                        )}
                      </ul>
                    )}
                    {typeof detail.validation?.quote_match_ratio === 'number' && (
                      <p className="mt-2 border-t border-border pt-2 text-[11px] text-muted">
                        Quote match ratio:{' '}
                        <span className="font-mono text-text/85">
                          {formatMetric(detail.validation.quote_match_ratio)}
                        </span>
                      </p>
                    )}
                  </div>
                </section>

                <section aria-labelledby="trace-answer-heading">
                  <h3 id="trace-answer-heading" className="text-xs font-semibold text-text">
                    Answer
                  </h3>
                  <p className="mt-2 whitespace-pre-wrap rounded-xl border border-border bg-raised/40 p-3 text-[13px] leading-relaxed text-text/85">
                    {detail.answer || 'No answer text recorded.'}
                  </p>
                </section>

                <section aria-labelledby="trace-citations-heading">
                  <h3 id="trace-citations-heading" className="flex items-center gap-1.5 text-xs font-semibold text-text">
                    <FileText size={12} className="text-muted" />
                    Citations ({detail.citations.length})
                  </h3>
                  {detail.citations.length === 0 ? (
                    <p className="mt-2 rounded-xl border border-border bg-raised/40 p-3 text-xs text-muted">
                      This trace has no citations.
                    </p>
                  ) : (
                    <ul className="mt-2 space-y-2" aria-label="Trace citations">
                      {detail.citations.map((citation, index) => (
                        <li
                          key={`${citation.chunk_id}-${index}`}
                          className="rounded-xl border border-border bg-raised/40 p-3"
                        >
                          <div className="flex items-center gap-2 text-[11px] text-text/85">
                            <span className="flex h-5 w-5 items-center justify-center rounded border border-border bg-panel font-mono text-[10px] text-accent">
                              {citation.index}
                            </span>
                            <span className="truncate" title={citation.filename}>
                              {citation.filename || 'unknown file'}
                            </span>
                            {citation.page !== null && citation.page !== undefined && (
                              <span className="shrink-0 text-muted">p. {citation.page}</span>
                            )}
                          </div>
                          <blockquote className="mt-2 border-l-2 border-border pl-3 text-[12px] leading-relaxed text-muted">
                            {excerpt(citation.quote, 240) || 'No quote recorded.'}
                          </blockquote>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>

                <p className="flex items-center gap-1.5 border-t border-border pt-3 text-[10px] text-muted">
                  <BarChart3 size={11} />
                  Trace id: <span className="truncate font-mono">{detail.trace_id}</span>
                </p>
              </>
            )}
          </div>
        </Drawer>
      )}
    </div>
  )
}
