import { lazy, startTransition, Suspense, useCallback, useEffect, useState } from 'react'

import { Shell } from './components/Shell'
import { useHealth } from './hooks/useHealth'
import { AskPage } from './pages/AskPage'
import { DocumentsPage } from './pages/DocumentsPage'
import { EvaluationPage } from './pages/EvaluationPage'
import type { Page, TraceContext } from './types'

// Recharts is only needed on the Traces page; keep it out of the initial bundle.
const TracesPage = lazy(() =>
  import('./pages/TracesPage').then((module) => ({ default: module.TracesPage })),
)

interface TraceFocus extends TraceContext {
  traceId: string
}

const NO_FOCUS: TraceFocus = {
  traceId: '',
  provider: null,
  model: null,
  latency_ms: null,
  confidence: null,
}

export default function App() {
  const [page, setPage] = useState<Page>('ask')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [traceFocus, setTraceFocus] = useState<TraceFocus>(NO_FOCUS)
  const health = useHealth()

  useEffect(() => {
    setMobileNavOpen(false)
  }, [page])

  // Lazy page loads must happen in a transition, otherwise React treats the
  // Suspense fallback as a synchronous update and drops the initiating click.
  const navigate = useCallback((next: Page) => {
    startTransition(() => setPage(next))
  }, [])

  const openTrace = useCallback((traceId: string, context?: TraceContext) => {
    startTransition(() => {
      setTraceFocus({
        traceId,
        provider: context?.provider ?? null,
        model: context?.model ?? null,
        latency_ms: context?.latency_ms ?? null,
        confidence: context?.confidence ?? null,
      })
      setPage('traces')
    })
  }, [])

  const onFocusHandled = useCallback(() => setTraceFocus(NO_FOCUS), [])

  return (
    <Shell
      page={page}
      onNavigate={navigate}
      health={health}
      mobileNavOpen={mobileNavOpen}
      onToggleMobileNav={setMobileNavOpen}
    >
      {/* Keep the conversation alive while browsing other sections. */}
      <div className={page === 'ask' ? '' : 'hidden'}>
        <AskPage onOpenTrace={openTrace} />
      </div>
      {page === 'documents' && <DocumentsPage />}
      {/* Keep run polling and results alive while browsing other sections. */}
      <div className={page === 'evaluation' ? '' : 'hidden'}>
        <EvaluationPage onOpenTrace={openTrace} />
      </div>
      {page === 'traces' && (
        <Suspense
          fallback={
            <div className="px-6 py-8 text-sm text-muted" role="status">
              Loading trace view…
            </div>
          }
        >
          <TracesPage focus={traceFocus} onFocusHandled={onFocusHandled} />
        </Suspense>
      )}
    </Shell>
  )
}
