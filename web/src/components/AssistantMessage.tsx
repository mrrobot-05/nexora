import { AlertTriangle, ChevronDown, Clock3, GitBranch, Layers3 } from 'lucide-react'

import type { QueryResponse, TraceContext } from '../types'
import { ConfidenceMeter } from './ConfidenceMeter'
import { MarkdownAnswer } from './MarkdownAnswer'

interface AssistantMessageProps {
  result: QueryResponse
  onOpenSources: (index: number) => void
  onOpenTrace: (traceId: string, context?: TraceContext) => void
}

export function AssistantMessage({ result, onOpenSources, onOpenTrace }: AssistantMessageProps) {
  const validation = result.validation
  const reasons = validation?.reasons ?? []
  const hasValidationNotes = reasons.length > 0 || validation?.injection_detected === true

  return (
    <div className="space-y-3">
      {result.abstained && (
        <div className="rounded-xl border border-danger/30 bg-danger/[0.07] p-3">
          <div className="flex items-start gap-2.5">
            <AlertTriangle size={15} strokeWidth={1.9} className="mt-0.5 shrink-0 text-danger" />
            <div>
              <div className="text-xs font-medium text-text">No grounded answer</div>
              <p className="mt-1 text-xs leading-relaxed text-muted">
                Nexora could not find enough evidence and chose not to guess.
              </p>
            </div>
          </div>
        </div>
      )}

      {result.degraded && (
        <div className="rounded-xl border border-warning/30 bg-warning/[0.07] p-3">
          <div className="flex items-start gap-2.5">
            <AlertTriangle size={15} strokeWidth={1.9} className="mt-0.5 shrink-0 text-warning" />
            <div>
              <div className="text-xs font-medium text-text">Degraded response</div>
              <p className="mt-1 text-xs leading-relaxed text-muted">
                Every real LLM provider failed. This answer came from a deterministic fallback and
                should not be treated as trustworthy.
              </p>
            </div>
          </div>
        </div>
      )}

      {result.answer ? (
        <MarkdownAnswer text={result.answer} onCitationClick={onOpenSources} />
      ) : (
        <p className="text-sm italic text-muted">No answer text returned.</p>
      )}

      <ConfidenceMeter value={result.confidence} />

      {hasValidationNotes && (
        <details className="group rounded-lg border border-border bg-raised/40">
          <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-[11px] text-muted hover:text-text">
            <GitBranch size={12} strokeWidth={1.8} />
            Validation notes
            <ChevronDown
              size={12}
              className="ml-auto transition-transform group-open:rotate-180"
            />
          </summary>
          <ul className="space-y-1 border-t border-border px-3 py-2 text-[11px] leading-relaxed text-muted">
            {reasons.map((reason, index) => (
              <li key={index}>· {reason}</li>
            ))}
            {validation?.injection_detected === true && (
              <li className="text-warning/90">· Potentially unsafe instructions were detected.</li>
            )}
          </ul>
        </details>
      )}

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-border pt-2.5 text-[11px] text-muted">
        <button
          type="button"
          onClick={() => onOpenSources(result.citations[0]?.index ?? 1)}
          disabled={result.citations.length === 0}
          className="flex items-center gap-1.5 rounded-md px-1 py-0.5 transition-colors hover:text-accent disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Layers3 size={12} strokeWidth={1.8} />
          Sources ({result.citations.length})
        </button>
        <span className="flex items-center gap-1.5">
          <Clock3 size={12} strokeWidth={1.8} />
          {Number.isFinite(result.latency_ms) ? `${result.latency_ms.toFixed(1)} ms` : '—'}
        </span>
        {result.trace_id && (
          <button
            type="button"
            onClick={() =>
              onOpenTrace(result.trace_id, {
                provider: null,
                model: null,
                latency_ms: result.latency_ms,
                confidence: result.confidence,
              })
            }
            title={`Inspect trace ${result.trace_id}`}
            aria-label={`Inspect trace ${result.trace_id}`}
            className="ml-auto rounded-md px-1 py-0.5 font-mono text-muted/70 transition-colors hover:text-accent focus-visible:ring-2 focus-visible:ring-accent/60"
          >
            {result.trace_id.length > 18 ? `${result.trace_id.slice(0, 18)}…` : result.trace_id}
          </button>
        )}
      </div>
    </div>
  )
}
