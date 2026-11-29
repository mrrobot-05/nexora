import { useEffect, useMemo, useRef } from 'react'
import { FileText, X } from 'lucide-react'

import type { Citation } from '../types'

interface SourcesDrawerProps {
  citations: Citation[]
  activeIndex: number | null
  onClose: () => void
}

function sourceMeta(citation: Citation): string[] {
  const parts: string[] = [citation.filename || 'unknown file']
  if (citation.page !== null && citation.page !== undefined) parts.push(`p. ${citation.page}`)
  // `section` is not in the v1 contract; render it only if a future API
  // version returns it.
  if (citation.section) parts.push(citation.section)
  return parts
}

export function SourcesDrawer({ citations, activeIndex, onClose }: SourcesDrawerProps) {
  const listRef = useRef<HTMLDivElement>(null)
  const ordered = useMemo(
    () => [...citations].sort((a, b) => a.index - b.index),
    [citations],
  )

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  useEffect(() => {
    if (activeIndex === null) return
    const node = listRef.current?.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`)
    node?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }, [activeIndex])

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Close sources"
        onClick={onClose}
        className="absolute inset-0 bg-black/60"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Sources"
        className="relative flex h-full w-full max-w-md flex-col border-l border-border bg-panel shadow-2xl"
      >
        <div className="flex shrink-0 items-start justify-between gap-3 border-b border-border px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold text-text">Sources</h2>
            <p className="mt-0.5 text-xs text-muted">
              {citations.length} {citations.length === 1 ? 'passage' : 'passages'} cited in this answer
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close sources"
            className="rounded-md border border-border bg-raised p-1.5 text-muted transition-colors hover:text-text"
          >
            <X size={15} />
          </button>
        </div>

        <div ref={listRef} className="flex-1 space-y-3 overflow-y-auto p-4">
          {ordered.length === 0 ? (
            <div className="rounded-xl border border-border bg-raised/50 p-4 text-sm text-muted">
              This answer has no cited sources.
            </div>
          ) : (
            ordered.map((citation) => {
              const active = citation.index === activeIndex
              return (
                <article
                  key={`${citation.index}-${citation.chunk_id}`}
                  data-index={citation.index}
                  className={`rounded-xl border p-3.5 transition-colors ${
                    active
                      ? 'border-accent/50 bg-raised ring-1 ring-inset ring-accent/20'
                      : 'border-border bg-raised/50'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span
                      className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md border font-mono text-[11px] ${
                        active
                          ? 'border-accent/40 bg-accent/15 text-accent'
                          : 'border-border bg-panel text-muted'
                      }`}
                    >
                      {citation.index}
                    </span>
                    <div className="flex min-w-0 items-center gap-1.5 text-xs text-text/90">
                      <FileText size={12} strokeWidth={1.8} className="shrink-0 text-muted" />
                      <span className="truncate" title={sourceMeta(citation).join(' · ')}>
                        {sourceMeta(citation).join(' · ')}
                      </span>
                    </div>
                  </div>
                  <blockquote className="mt-3 border-l-2 border-border pl-3 text-[13px] leading-relaxed text-muted">
                    {citation.quote || 'No quote provided.'}
                  </blockquote>
                </article>
              )
            })
          )}
        </div>
      </aside>
    </div>
  )
}
