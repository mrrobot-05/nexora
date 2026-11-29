import { useEffect, useRef, useState } from 'react'
import { Check, ChevronDown, FileText } from 'lucide-react'

import type { DocumentMeta } from '../types'

interface DocumentFilterProps {
  documents: DocumentMeta[]
  selected: string[]
  onChange: (docIds: string[]) => void
}

const STATUS_COLORS: Record<string, string> = {
  ready: 'bg-accent',
  processing: 'bg-warning',
  pending: 'bg-muted/50',
  failed: 'bg-danger',
}

export function DocumentFilter({ documents, selected, onChange }: DocumentFilterProps) {
  const [open, setOpen] = useState(false)
  const container = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: MouseEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const toggle = (docId: string) => {
    onChange(
      selected.includes(docId)
        ? selected.filter((id) => id !== docId)
        : [...selected, docId],
    )
  }

  const label =
    selected.length === 0
      ? 'All documents'
      : selected.length === 1
        ? '1 document'
        : `${selected.length} documents`

  return (
    <div ref={container} className="relative">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-haspopup="listbox"
        className={`flex w-full items-center justify-between gap-2 rounded-lg border bg-panel px-3 py-2 text-xs transition-colors sm:w-48 ${
          selected.length > 0
            ? 'border-accent/40 text-text'
            : 'border-border text-muted hover:border-muted/50 hover:text-text'
        }`}
      >
        <span className="flex min-w-0 items-center gap-2">
          <FileText size={13} strokeWidth={1.8} className="shrink-0" />
          <span className="truncate">{label}</span>
        </span>
        <ChevronDown size={13} className={`shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div className="absolute right-0 z-30 mt-2 w-[min(20rem,calc(100vw-2rem))] rounded-xl border border-border bg-panel shadow-xl">
          <div className="flex items-center justify-between border-b border-border px-3 py-2.5">
            <span className="text-xs font-medium text-text">Search in</span>
            {selected.length > 0 && (
              <button
                type="button"
                onClick={() => onChange([])}
                className="text-[11px] text-accent hover:underline"
              >
                Clear filter
              </button>
            )}
          </div>
          <div role="listbox" aria-multiselectable className="max-h-64 overflow-y-auto p-1.5">
            {documents.length === 0 ? (
              <p className="px-2.5 py-3 text-xs text-muted">No documents indexed yet.</p>
            ) : (
              documents.map((doc) => {
                const checked = selected.includes(doc.doc_id)
                return (
                  <button
                    key={doc.doc_id}
                    type="button"
                    role="option"
                    aria-selected={checked}
                    onClick={() => toggle(doc.doc_id)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-raised"
                  >
                    <span
                      className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                        checked ? 'border-accent bg-accent text-bg' : 'border-border bg-raised'
                      }`}
                    >
                      {checked && <Check size={11} strokeWidth={3} />}
                    </span>
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        STATUS_COLORS[doc.status] ?? 'bg-muted/50'
                      }`}
                      title={doc.status}
                    />
                    <span className="min-w-0 flex-1 truncate text-xs text-text/90" title={doc.filename}>
                      {doc.filename}
                    </span>
                  </button>
                )
              })
            )}
          </div>
          <p className="border-t border-border px-3 py-2 text-[11px] text-muted">
            Leave empty to search every document.
          </p>
        </div>
      )}
    </div>
  )
}
