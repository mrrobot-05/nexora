import { Menu, RotateCw } from 'lucide-react'

import type { HealthState } from '../hooks/useHealth'
import type { Page } from '../types'

const TITLES: Record<Page, { title: string; subtitle: string }> = {
  ask: { title: 'Ask', subtitle: 'Grounded answers over your documents' },
  documents: { title: 'Documents', subtitle: 'Manage the indexed corpus' },
  evaluation: { title: 'Evaluation', subtitle: 'Golden-set quality runs' },
  traces: { title: 'Traces', subtitle: 'Execution timelines for answered queries' },
}

interface TopBarProps {
  page: Page
  health: HealthState
  onOpenMobileNav: () => void
}

export function TopBar({ page, health, onOpenMobileNav }: TopBarProps) {
  const { connection, lastChecked, refresh, error } = health
  const meta = TITLES[page]

  const status = {
    ok: { label: 'Connected', dot: 'bg-accent', text: 'text-accent' },
    degraded: { label: 'Degraded', dot: 'bg-warning', text: 'text-warning' },
    offline: { label: 'Offline', dot: 'bg-danger', text: 'text-danger' },
    loading: { label: 'Connecting…', dot: 'bg-muted/50', text: 'text-muted' },
  }[connection]

  const checked = lastChecked
    ? `Checked ${lastChecked.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
    : 'Not checked yet'

  return (
    <header className="sticky top-0 z-20 flex h-16 shrink-0 items-center justify-between gap-3 border-b border-border bg-bg/95 px-4 backdrop-blur-sm sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          aria-label="Open navigation"
          onClick={onOpenMobileNav}
          className="-ml-1 rounded-md p-1.5 text-muted hover:bg-raised hover:text-text md:hidden"
        >
          <Menu size={18} />
        </button>
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold text-text">{meta.title}</h1>
          <p className="hidden truncate text-xs text-muted sm:block">{meta.subtitle}</p>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <div
          className="hidden items-center gap-2 rounded-full border border-border bg-panel px-3 py-1.5 sm:flex"
          title={error ?? checked}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${status.dot}`} />
          <span className={`text-xs font-medium ${status.text}`}>{status.label}</span>
        </div>
        <button
          type="button"
          onClick={refresh}
          aria-label="Refresh connection status"
          title={`${checked}${error ? ` · ${error}` : ''}`}
          className="rounded-md border border-border bg-panel p-1.5 text-muted transition-colors hover:bg-raised hover:text-text"
        >
          <RotateCw size={14} strokeWidth={1.8} />
        </button>
      </div>
    </header>
  )
}
