import { Fragment, useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  Download,
  Info,
  Play,
  RefreshCw,
  XCircle,
} from 'lucide-react'

import {
  ApiError,
  getDatasetSummary,
  getEvalRun,
  getMetricDefinitions,
  getSystemInfo,
  listEvalRuns,
  startEvaluation,
} from '../api'
import { ErrorAlert } from '../components/ErrorAlert'
import { SkeletonCard, SkeletonLine, SkeletonRows } from '../components/Skeleton'
import { StatusBadge, runTone } from '../components/StatusBadge'
import {
  excerpt,
  formatCount,
  formatDate,
  formatMetric,
  formatMs,
  metricCount,
} from '../lib/format'
import type {
  DatasetSummary,
  EvalCase,
  EvalRunDetail,
  EvalRunItem,
  MetricDefinition,
  SystemInfoResponse,
  TraceContext,
} from '../types'

const POLL_MS = 1500
const POLL_DEADLINE_MS = 120_000
const CONCURRENCY = [1, 2, 4]

const METRIC_KEYS = [
  'recall@k',
  'mrr',
  'ndcg@k',
  'citation_precision',
  'citation_recall',
  'faithfulness',
  'answer_similarity',
  'abstention_accuracy',
  'latency_p50_ms',
  'latency_p95_ms',
]
const LATENCY_KEYS = new Set(['latency_p50_ms', 'latency_p95_ms'])

function runStatus(run: EvalRunItem): string {
  return run.status ?? 'complete'
}

function providerMix(cases: EvalCase[]): Record<string, number> {
  const mix: Record<string, number> = {}
  for (const item of cases) {
    const provider = typeof item.provider === 'string' && item.provider ? item.provider : 'unknown'
    mix[provider] = (mix[provider] ?? 0) + 1
  }
  return mix
}

function futureField(value: unknown, name: string): unknown {
  if (typeof value === 'object' && value !== null) {
    return (value as Record<string, unknown>)[name]
  }
  return undefined
}

interface EvaluationPageProps {
  onOpenTrace: (traceId: string, context?: TraceContext) => void
}

export function EvaluationPage({ onOpenTrace }: EvaluationPageProps) {
  const [dataset, setDataset] = useState<DatasetSummary | null>(null)
  const [definitions, setDefinitions] = useState<Record<string, MetricDefinition>>({})
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null)
  const [runs, setRuns] = useState<EvalRunItem[]>([])
  const [runsLoading, setRunsLoading] = useState(true)
  const [runsError, setRunsError] = useState<ApiError | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<EvalRunDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<ApiError | null>(null)
  const [activeId, setActiveId] = useState<string | null>(null)
  const [activeDetail, setActiveDetail] = useState<EvalRunDetail | null>(null)
  const [activeError, setActiveError] = useState<ApiError | null>(null)
  const [pollTimedOut, setPollTimedOut] = useState(false)
  const [startBusy, setStartBusy] = useState(false)
  const [startError, setStartError] = useState<ApiError | null>(null)
  const [expandedCase, setExpandedCase] = useState<string | null>(null)
  const [form, setForm] = useState({
    name: '',
    limit: '',
    difficulty: 'all',
    provider: 'auto',
    concurrency: 1,
  })

  const loadRuns = useCallback(async () => {
    setRunsLoading(true)
    try {
      const response = await listEvalRuns()
      setRuns(response.items)
      setRunsError(null)
    } catch (cause) {
      setRunsError(
        cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not load runs'),
      )
    } finally {
      setRunsLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadRuns()
    getDatasetSummary()
      .then(setDataset)
      .catch(() => setDataset(null))
    getMetricDefinitions()
      .then((response) => setDefinitions(response.definitions))
      .catch(() => setDefinitions({}))
    getSystemInfo()
      .then(setSystemInfo)
      .catch(() => setSystemInfo(null))
  }, [loadRuns])

  const loadDetail = useCallback(async (runId: string) => {
    setDetailLoading(true)
    setDetailError(null)
    setDetail(null)
    try {
      setDetail(await getEvalRun(runId))
    } catch (cause) {
      setDetailError(
        cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not load run'),
      )
    } finally {
      setDetailLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!selectedId) {
      setDetail(null)
      return
    }
    void loadDetail(selectedId)
  }, [selectedId, loadDetail])

  // In-flight jobs are memory-only: poll the id until it settles, then refresh
  // history and open the finished result automatically.
  useEffect(() => {
    if (!activeId) return
    let cancelled = false
    let finished = false
    const started = Date.now()
    const tick = async () => {
      try {
        const response = await getEvalRun(activeId)
        if (cancelled) return
        setActiveDetail(response)
        setActiveError(null)
        setRuns((previous) =>
          previous.map((run) =>
            run.run_id === activeId ? { ...run, status: response.status } : run,
          ),
        )
        if (response.status === 'complete' || response.status === 'failed') {
          finished = true
          setActiveId(null)
          setSelectedId(activeId)
          void loadRuns()
        }
      } catch (cause) {
        if (cancelled) return
        setActiveError(
          cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Polling failed'),
        )
      }
      if (!cancelled && !finished && Date.now() - started >= POLL_DEADLINE_MS) {
        setPollTimedOut(true)
        setActiveId(null)
      }
    }
    void tick()
    const timer = window.setInterval(() => void tick(), POLL_MS)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [activeId, loadRuns])

  const startRun = async () => {
    const limit = form.limit.trim() === '' ? undefined : Number(form.limit)
    if (limit !== undefined && (!Number.isInteger(limit) || limit < 1)) {
      setStartError(new ApiError(0, 'validation_error', 'Limit must be a whole number of at least 1.'))
      return
    }
    setStartBusy(true)
    setStartError(null)
    setActiveError(null)
    setPollTimedOut(false)
    setActiveDetail(null)
    try {
      const response = await startEvaluation({
        name: form.name.trim() || undefined,
        limit,
        concurrency: form.concurrency,
      })
      setActiveId(response.run_id)
      setSelectedId(null)
      setDetail(null)
      void loadRuns()
    } catch (cause) {
      setStartError(
        cause instanceof ApiError ? cause : new ApiError(0, 'client_error', 'Could not start run'),
      )
    } finally {
      setStartBusy(false)
    }
  }

  const metrics = detail?.metrics ?? {}
  const cases = detail?.per_item ?? []
  const mix = useMemo(() => providerMix(cases), [cases])
  const configuredProvider = systemInfo?.settings.llm_primary ?? null
  const authoritativeContamination = futureField(detail, 'contaminated')
  const contaminated =
    authoritativeContamination === true ||
    (configuredProvider !== null &&
      configuredProvider.toLowerCase() !== 'mock' &&
      (mix.mock ?? 0) > 0)

  const byDifficulty = useMemo(() => {
    const groups: Record<string, { total: number; passed: number }> = {}
    for (const item of cases) {
      const key = item.difficulty || 'unknown'
      groups[key] ??= { total: 0, passed: 0 }
      groups[key].total += 1
      if (item.pass) groups[key].passed += 1
    }
    return Object.entries(groups).sort(([a], [b]) => a.localeCompare(b))
  }, [cases])

  const downloadJson = () => {
    if (!detail) return
    const blob = new Blob([JSON.stringify(detail, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${detail.run_id}.json`
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    URL.revokeObjectURL(url)
  }

  const from = 0
  const total = runs.length
  const activeStatus = activeDetail?.status ?? 'running'

  return (
    <div className="px-4 py-6 sm:px-6 sm:py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Dataset + run configuration */}
        <div className="grid gap-4 lg:grid-cols-[1fr_1.25fr]">
          <section
            aria-labelledby="dataset-heading"
            className="rounded-2xl border border-border bg-panel p-5"
          >
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-muted">
              <BarChart3 size={13} strokeWidth={1.8} />
              Golden set
            </div>
            <h2 id="dataset-heading" className="mt-2 text-sm font-semibold text-text">
              {dataset ? `${dataset.cases} evaluation cases` : 'Dataset summary unavailable'}
            </h2>
            {dataset ? (
              <>
                <div className="mt-4 flex flex-wrap gap-2">
                  {Object.entries(dataset.by_difficulty).map(([name, count]) => (
                    <span
                      key={name}
                      className="rounded-lg border border-border bg-raised px-2.5 py-1.5 text-xs text-text/85"
                    >
                      <span className="capitalize">{name}</span>{' '}
                      <span className="font-mono text-muted">×{count}</span>
                    </span>
                  ))}
                </div>
                <p className="mt-3 truncate text-[11px] text-muted" title={dataset.path}>
                  {dataset.path}
                </p>
              </>
            ) : (
              <p className="mt-2 text-xs leading-relaxed text-muted">
                The dataset endpoint did not return a summary. Runs may still work if the golden file
                exists.
              </p>
            )}
          </section>

          <section
            aria-labelledby="run-heading"
            className="rounded-2xl border border-border bg-panel p-5"
          >
            <h2 id="run-heading" className="text-sm font-semibold text-text">
              Start a run
            </h2>
            <p className="mt-1 text-xs text-muted">
              The API accepts a name, case limit and concurrency. Difficulty and provider are shown
              for context only (see note below).
            </p>
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label htmlFor="eval-name" className="mb-1 block text-[11px] text-muted">
                  Run name
                </label>
                <input
                  id="eval-name"
                  type="text"
                  value={form.name}
                  maxLength={120}
                  onChange={(event) => setForm({ ...form, name: event.target.value })}
                  placeholder="golden"
                  className="w-full rounded-lg border border-border bg-raised px-3 py-2 text-xs text-text placeholder:text-muted/70 focus:border-accent/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
                />
              </div>
              <div>
                <label htmlFor="eval-limit" className="mb-1 block text-[11px] text-muted">
                  Case limit
                </label>
                <input
                  id="eval-limit"
                  type="number"
                  min={1}
                  max={10000}
                  value={form.limit}
                  onChange={(event) => setForm({ ...form, limit: event.target.value })}
                  placeholder={dataset ? String(dataset.cases) : 'all'}
                  className="w-full rounded-lg border border-border bg-raised px-3 py-2 text-xs text-text placeholder:text-muted/70 focus:border-accent/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
                />
              </div>
              <div>
                <label htmlFor="eval-concurrency" className="mb-1 block text-[11px] text-muted">
                  Concurrency
                </label>
                <select
                  id="eval-concurrency"
                  value={form.concurrency}
                  onChange={(event) =>
                    setForm({ ...form, concurrency: Number(event.target.value) })
                  }
                  className="w-full rounded-lg border border-border bg-raised px-3 py-2 text-xs text-text focus:border-accent/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  {CONCURRENCY.map((value) => (
                    <option key={value} value={value}>
                      {value} {value === 1 ? '(sequential)' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="eval-difficulty" className="mb-1 block text-[11px] text-muted">
                  Difficulty <span className="text-warning">(ignored by API v1)</span>
                </label>
                <select
                  id="eval-difficulty"
                  value={form.difficulty}
                  disabled
                  aria-describedby="eval-filter-note"
                  onChange={(event) => setForm({ ...form, difficulty: event.target.value })}
                  className="w-full cursor-not-allowed rounded-lg border border-border bg-raised px-3 py-2 text-xs text-muted opacity-60"
                >
                  <option value="all">All difficulties</option>
                  {Object.keys(dataset?.by_difficulty ?? {}).map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="eval-provider" className="mb-1 block text-[11px] text-muted">
                  Provider <span className="text-warning">(fixed by server)</span>
                </label>
                <select
                  id="eval-provider"
                  value={form.provider}
                  disabled
                  aria-describedby="eval-filter-note"
                  onChange={(event) => setForm({ ...form, provider: event.target.value })}
                  className="w-full cursor-not-allowed rounded-lg border border-border bg-raised px-3 py-2 text-xs text-muted opacity-60"
                >
                  <option value="auto">
                    {configuredProvider ? `Server default (${configuredProvider})` : 'Server default'}
                  </option>
                </select>
              </div>
            </div>
            <p id="eval-filter-note" className="mt-3 flex items-start gap-1.5 text-[11px] leading-relaxed text-warning/90">
              <Info size={12} strokeWidth={1.8} className="mt-0.5 shrink-0" />
              API v1 has no difficulty or per-run provider filter; the runner uses the configured
              primary provider over the full dataset.
            </p>
            {startError && (
              <div className="mt-3">
                <ErrorAlert error={startError} />
              </div>
            )}
            <button
              type="button"
              onClick={() => void startRun()}
              disabled={startBusy || activeId !== null}
              className="mt-4 flex items-center gap-2 rounded-lg bg-accent px-3.5 py-2 text-xs font-medium text-bg transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
            >
              <Play size={13} strokeWidth={2.2} />
              {startBusy ? 'Starting…' : activeId ? 'Run in progress' : 'Run evaluation'}
            </button>
          </section>
        </div>

        {/* Live run */}
        {activeId && (
          <section
            aria-live="polite"
            aria-labelledby="active-heading"
            className="rounded-2xl border border-info/30 bg-panel p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 id="active-heading" className="flex items-center gap-2 text-sm font-semibold text-text">
                  <Activity size={14} className="text-accent" />
                  Evaluation running
                </h2>
                <p className="mt-1 font-mono text-[11px] text-muted">{activeId}</p>
              </div>
              <StatusBadge label={activeStatus} tone={runTone(activeStatus)} />
            </div>
            <div
              role="progressbar"
              aria-label="Evaluation progress"
              aria-valuetext="Running; the API does not report per-case progress"
              className="nx-progress-indeterminate mt-4 h-2 overflow-hidden rounded-full bg-raised"
            >
              <div className="nx-progress-bar h-full w-1/3 rounded-full bg-accent" />
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">
              Started {formatDate(activeDetail?.created_at)} · target {activeDetail?.cases || dataset?.cases || 'all'} cases.
              The v1 API does not expose per-case progress, so this bar is indeterminate.
            </p>
            {activeError && (
              <div className="mt-3">
                <ErrorAlert error={activeError} />
              </div>
            )}
          </section>
        )}
        {activeError && !activeId && (
          <div className="rounded-2xl border border-border bg-panel p-5">
            <p className="text-xs text-text">
              Could not keep polling the active run. It may have been discarded by a backend restart.
            </p>
            <button
              type="button"
              onClick={() => {
                setActiveError(null)
                setActiveId(null)
                void loadRuns()
              }}
              className="mt-3 rounded-lg border border-border bg-raised px-3 py-1.5 text-xs text-text hover:bg-raised/70 focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              Dismiss and refresh history
            </button>
          </div>
        )}
        {pollTimedOut && (
          <div className="rounded-2xl border border-warning/30 bg-warning/[0.07] p-4 text-xs text-warning">
            The run is taking longer than the 2-minute polling window. Check run history in a moment;
            completed runs remain available even if this page stops following the id.
          </div>
        )}

        {/* Run history */}
        <section aria-labelledby="history-heading" className="rounded-2xl border border-border bg-panel">
          <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-4">
            <div>
              <h2 id="history-heading" className="text-sm font-semibold text-text">
                Run history
              </h2>
              <p className="mt-0.5 text-xs text-muted">Most recent {total} runs</p>
            </div>
            <button
              type="button"
              onClick={() => void loadRuns()}
              aria-label="Refresh evaluation runs"
              className="rounded-lg border border-border bg-raised p-2 text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              <RefreshCw size={14} strokeWidth={1.8} />
            </button>
          </div>
          <div className="px-5 py-4">
            {runsError && (
              <div className="space-y-3">
                <ErrorAlert error={runsError} />
                <button
                  type="button"
                  onClick={() => void loadRuns()}
                  className="rounded-lg border border-border bg-raised px-3 py-1.5 text-xs text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  Retry
                </button>
              </div>
            )}
            {!runsError && runsLoading && <SkeletonRows rows={3} />}
            {!runsError && !runsLoading && from >= total && (
              <div className="rounded-xl border border-border bg-raised/40 px-4 py-8 text-center">
                <BarChart3 size={22} strokeWidth={1.6} className="mx-auto text-muted" />
                <p className="mt-2 text-sm font-medium text-text">No evaluation runs yet</p>
                <p className="mt-1 text-xs text-muted">
                  Start one above, or run <code className="font-mono text-accent">make eval</code> from
                  the command line.
                </p>
              </div>
            )}
            {!runsError && !runsLoading && total > 0 && (
              <ul className="space-y-2" aria-label="Evaluation runs">
                {runs.map((run) => {
                  const status = runStatus(run)
                  const selected = run.run_id === selectedId
                  return (
                    <li key={run.run_id}>
                      <button
                        type="button"
                        onClick={() => setSelectedId(run.run_id)}
                        aria-pressed={selected}
                        className={`flex w-full flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border px-3.5 py-3 text-left transition-colors focus-visible:ring-2 focus-visible:ring-accent/60 ${
                          selected
                            ? 'border-accent/40 bg-raised ring-1 ring-inset ring-accent/15'
                            : 'border-border bg-raised/40 hover:border-accent/30'
                        }`}
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-xs font-medium text-text">
                            {run.name || 'unnamed run'}
                          </span>
                          <span className="mt-0.5 block truncate font-mono text-[10px] text-muted" title={run.run_id}>
                            {run.run_id}
                          </span>
                        </span>
                        <span className="text-[11px] text-muted">{formatDate(run.created_at)}</span>
                        <span className="font-mono text-[11px] text-muted">{formatCount(run.cases)} cases</span>
                        <span className="font-mono text-[11px] text-muted">{formatMs(run.duration_ms)}</span>
                        <StatusBadge label={status} tone={runTone(status)} />
                      </button>
                    </li>
                  )
                })}
              </ul>
            )}
          </div>
        </section>

        {/* Selected run */}
        {selectedId && (
          <section aria-labelledby="result-heading" className="rounded-2xl border border-border bg-panel">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-5 py-4">
              <div className="min-w-0">
                <h2 id="result-heading" className="text-sm font-semibold text-text">
                  Run results
                </h2>
                <p className="mt-0.5 truncate font-mono text-[11px] text-muted" title={selectedId}>
                  {selectedId}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={downloadJson}
                  disabled={!detail}
                  className="flex items-center gap-1.5 rounded-lg border border-border bg-raised px-2.5 py-2 text-xs text-muted transition-colors hover:text-text disabled:opacity-40 focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  <Download size={13} strokeWidth={1.8} />
                  Download JSON
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedId(null)}
                  aria-label="Close run results"
                  className="rounded-lg border border-border bg-raised p-2 text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                >
                  <XCircle size={14} />
                </button>
              </div>
            </div>

            <div className="px-5 py-4">
              {detailLoading && (
                <div className="space-y-4" role="status" aria-label="Loading run result">
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {Array.from({ length: 8 }, (_, index) => (
                      <SkeletonCard key={index} lines={2} />
                    ))}
                  </div>
                  <SkeletonLine className="w-1/3" />
                  <SkeletonRows rows={3} />
                </div>
              )}
              {detailError && (
                <div className="space-y-3">
                  <ErrorAlert error={detailError} />
                  <button
                    type="button"
                    onClick={() => void loadDetail(selectedId)}
                    className="rounded-lg border border-border bg-raised px-3 py-1.5 text-xs text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                  >
                    Retry
                  </button>
                </div>
              )}
              {detail && (
                <div className="space-y-6">
                  {detail.status === 'running' && (
                    <div className="flex items-center gap-2 rounded-xl border border-border bg-raised/50 p-3 text-xs text-muted">
                      <Activity size={14} className="animate-pulse text-accent" />
                      This run is still in progress. Results will populate when it finishes.
                    </div>
                  )}
                  {detail.status === 'failed' && (
                    <div role="alert" className="rounded-xl border border-danger/30 bg-danger/[0.07] p-3.5">
                      <div className="flex items-start gap-2.5">
                        <XCircle size={15} className="mt-0.5 shrink-0 text-danger" />
                        <div>
                          <p className="text-xs font-medium text-text">Run failed</p>
                          <p className="mt-1 break-words font-mono text-[11px] leading-relaxed text-muted">
                            {detail.error || 'The API did not provide an error reason.'}
                          </p>
                        </div>
                      </div>
                    </div>
                  )}
                  {contaminated && (
                    <div role="alert" className="rounded-xl border border-warning/30 bg-warning/[0.07] p-3.5">
                      <div className="flex items-start gap-2.5">
                        <AlertTriangle size={15} className="mt-0.5 shrink-0 text-warning" />
                        <div>
                          <p className="text-xs font-medium text-text">Run may be contaminated</p>
                          <p className="mt-1 text-xs leading-relaxed text-muted">
                            {configuredProvider ? `The configured provider is ${configuredProvider}, but ` : ''}
                            {mix.mock ?? 0} of {cases.length} cases were answered by mock. Treat these
                            metrics as a plumbing check, not a model-quality result.
                          </p>
                        </div>
                      </div>
                    </div>
                  )}
                  {Object.keys(mix).length > 0 && (
                    <p className="text-[11px] text-muted">
                      Provider mix:{' '}
                      {Object.entries(mix)
                        .map(([name, count]) => `${name} ×${count}`)
                        .join(' · ')}
                    </p>
                  )}

                  {/* Metric cards */}
                  <div>
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-muted">
                      Metrics
                    </h3>
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                      {METRIC_KEYS.map((key) => {
                        const value = metrics[key]
                        const count = metricCount(metrics, key)
                        const definition = definitions[key]
                        return (
                          <div
                            key={key}
                            title={definition?.description}
                            className="rounded-xl border border-border bg-raised/50 px-3.5 py-3"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="truncate font-mono text-[10px] uppercase tracking-wide text-muted">
                                {key}
                              </span>
                              {definition?.retrieval_level && (
                                <span
                                  className="shrink-0 rounded border border-border px-1 py-0.5 text-[9px] text-muted"
                                  title="Requires the retrieved ranking to be persisted in the trace"
                                >
                                  retrieval
                                </span>
                              )}
                            </div>
                            <div className="mt-2 font-mono text-lg tabular-nums text-text">
                              {LATENCY_KEYS.has(key) ? formatMs(value) : formatMetric(value)}
                            </div>
                            <div className="mt-0.5 text-[10px] text-muted">
                              n = {count ?? (typeof value === 'number' ? formatCount(detail.cases) : '—')}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>

                  {/* Difficulty slice */}
                  <div>
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-muted">
                      By difficulty
                    </h3>
                    {byDifficulty.length === 0 ? (
                      <p className="rounded-xl border border-border bg-raised/40 p-3 text-xs text-muted">
                        No per-case data in this run.
                      </p>
                    ) : (
                      <div className="overflow-x-auto">
                        <table className="w-full min-w-[420px] text-xs">
                          <caption className="sr-only">Pass rate by difficulty</caption>
                          <thead>
                            <tr className="border-b border-border text-[10px] uppercase tracking-wide text-muted">
                              <th scope="col" className="px-3 py-2 text-left font-medium">Difficulty</th>
                              <th scope="col" className="px-3 py-2 text-right font-medium">Cases</th>
                              <th scope="col" className="px-3 py-2 text-right font-medium">Passed</th>
                              <th scope="col" className="px-3 py-2 text-left font-medium">Pass rate</th>
                            </tr>
                          </thead>
                          <tbody>
                            {byDifficulty.map(([name, stats]) => {
                              const rate = stats.total > 0 ? stats.passed / stats.total : 0
                              return (
                                <tr key={name} className="border-b border-border/60 last:border-0">
                                  <td className="px-3 py-2 capitalize text-text">{name}</td>
                                  <td className="px-3 py-2 text-right font-mono tabular-nums text-muted">
                                    {stats.total}
                                  </td>
                                  <td className="px-3 py-2 text-right font-mono tabular-nums text-muted">
                                    {stats.passed}
                                  </td>
                                  <td className="px-3 py-2">
                                    <div className="flex items-center gap-2">
                                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-border">
                                        <div
                                          className={`h-full rounded-full ${rate >= 0.8 ? 'bg-accent' : rate >= 0.5 ? 'bg-warning' : 'bg-danger'}`}
                                          style={{ width: `${rate * 100}%` }}
                                        />
                                      </div>
                                      <span className="w-10 text-right font-mono tabular-nums text-text/80">
                                        {(rate * 100).toFixed(0)}%
                                      </span>
                                    </div>
                                  </td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  {/* Per-case table */}
                  <div>
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-muted">
                      Cases ({cases.length})
                    </h3>
                    {cases.length === 0 ? (
                      <p className="rounded-xl border border-border bg-raised/40 p-3 text-xs text-muted">
                        No per-case results were returned for this run.
                      </p>
                    ) : (
                      <div className="overflow-x-auto rounded-xl border border-border">
                        <table className="w-full min-w-[880px] text-left text-xs">
                          <caption className="sr-only">Per-case evaluation results</caption>
                          <thead>
                            <tr className="border-b border-border bg-raised/40 text-[10px] uppercase tracking-wide text-muted">
                              <th scope="col" className="px-3 py-2 font-medium">ID</th>
                              <th scope="col" className="px-3 py-2 font-medium">Query</th>
                              <th scope="col" className="px-3 py-2 font-medium">Verdict</th>
                              <th scope="col" className="px-3 py-2 font-medium">Answer excerpt</th>
                              <th scope="col" className="px-3 py-2 font-medium">Citations</th>
                              <th scope="col" className="px-3 py-2 font-medium">Latency</th>
                            </tr>
                          </thead>
                          <tbody>
                            {cases.map((item) => {
                              const key = String(item.id ?? '')
                              const expanded = expandedCase === key
                              return (
                                <Fragment key={key}>
                                  <tr
                                    className={`border-b border-border/60 last:border-0 ${expanded ? 'bg-raised/40' : ''}`}
                                  >
                                    <td className="px-3 py-2.5 align-top font-mono text-[11px] text-text/85">
                                      {key || '—'}
                                    </td>
                                    <td className="max-w-[260px] px-3 py-2.5 align-top">
                                      <div className="nx-cell-clamp text-text/85" title={item.query}>
                                        {item.query || '—'}
                                      </div>
                                      {item.difficulty && (
                                        <span className="mt-1 inline-block rounded border border-border bg-panel px-1.5 py-0.5 text-[10px] capitalize text-muted">
                                          {item.difficulty}
                                        </span>
                                      )}
                                    </td>
                                    <td className="px-3 py-2.5 align-top">
                                      <div className="flex items-center gap-2">
                                        <StatusBadge
                                          label={item.pass ? 'PASS' : 'FAIL'}
                                          tone={item.pass ? 'accent' : 'danger'}
                                        />
                                        <button
                                          type="button"
                                          onClick={() => setExpandedCase(expanded ? null : key)}
                                          aria-expanded={expanded}
                                          aria-label={`${expanded ? 'Hide' : 'Show'} details for case ${key}`}
                                          className="rounded p-0.5 text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/60"
                                        >
                                          <ChevronDown
                                            size={13}
                                            className={`transition-transform ${expanded ? 'rotate-180' : ''}`}
                                          />
                                        </button>
                                      </div>
                                    </td>
                                    <td className="max-w-[320px] px-3 py-2.5 align-top text-muted">
                                      <div className="nx-cell-clamp" title={item.answer}>
                                        {excerpt(item.answer) || '—'}
                                      </div>
                                    </td>
                                    <td className="max-w-[220px] px-3 py-2.5 align-top text-muted">
                                      <div className="nx-cell-clamp" title={(item.cited_filenames ?? []).join(', ')}>
                                        {item.cited_filenames?.length
                                          ? item.cited_filenames.join(', ')
                                          : 'None'}
                                      </div>
                                    </td>
                                    <td className="whitespace-nowrap px-3 py-2.5 align-top font-mono text-[11px] text-muted">
                                      {formatMs(item.latency_ms)}
                                    </td>
                                  </tr>
                                  {expanded && (
                                    <tr className="border-b border-border/60 bg-raised/30">
                                      <td colSpan={6} className="px-4 py-3">
                                        <dl className="grid gap-3 text-[11px] leading-relaxed sm:grid-cols-2">
                                          <div>
                                            <dt className="font-medium text-muted">Reason</dt>
                                            <dd className="mt-0.5 text-text/85">{item.reason || '—'}</dd>
                                          </div>
                                          <div>
                                            <dt className="font-medium text-muted">Expected answer</dt>
                                            <dd className="mt-0.5 text-text/85">{item.expected_answer || '—'}</dd>
                                          </div>
                                          <div>
                                            <dt className="font-medium text-muted">Checks</dt>
                                            <dd className="mt-0.5 flex flex-wrap gap-1.5">
                                              {Object.entries(item.checks ?? {}).length === 0
                                                ? '—'
                                                : Object.entries(item.checks ?? {}).map(([name, ok]) => (
                                                    <span
                                                      key={name}
                                                      className={`rounded border px-1.5 py-0.5 ${ok ? 'border-accent/30 bg-accent/10 text-accent' : 'border-danger/30 bg-danger/10 text-danger'}`}
                                                    >
                                                      {name}: {ok ? 'ok' : 'fail'}
                                                    </span>
                                                  ))}
                                            </dd>
                                          </div>
                                          <div>
                                            <dt className="font-medium text-muted">Retrieval metrics</dt>
                                            <dd className="mt-0.5 text-text/85">
                                              {item.retrieval_metrics_available === false
                                                ? 'Unavailable — ranking was not persisted'
                                                : 'Available'}
                                            </dd>
                                          </div>
                                          <div className="sm:col-span-2">
                                            <dt className="font-medium text-muted">Full answer</dt>
                                            <dd className="mt-0.5 whitespace-pre-wrap text-text/85">
                                              {item.answer || '—'}
                                            </dd>
                                          </div>
                                        </dl>
                                        {item.trace_id && (
                                          <button
                                            type="button"
                                            onClick={() => onOpenTrace(item.trace_id as string)}
                                            className="mt-3 flex items-center gap-1.5 rounded-lg border border-border bg-panel px-2.5 py-1.5 text-[11px] text-muted hover:text-accent focus-visible:ring-2 focus-visible:ring-accent/60"
                                          >
                                            <Activity size={12} strokeWidth={1.8} />
                                            Inspect trace {item.trace_id.slice(0, 12)}…
                                          </button>
                                        )}
                                      </td>
                                    </tr>
                                  )}
                                </Fragment>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  <p className="flex items-start gap-1.5 border-t border-border pt-3 text-[11px] leading-relaxed text-muted">
                    <CheckCircle2 size={12} className="mt-0.5 shrink-0 text-accent" />
                    Metrics are per-case means with their contributing <code className="font-mono">n</code> counts.
                    `null` values mean no cases contributed that metric, not a score of zero.
                  </p>
                </div>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
