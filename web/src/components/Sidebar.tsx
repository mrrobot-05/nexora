import { Activity, BarChart3, FileText, MessageSquare, Sparkles, X } from 'lucide-react'

import type { HealthState } from '../hooks/useHealth'
import type { Page } from '../types'
import { HealthPanel } from './HealthPanel'

interface NavItem {
  id: Page
  label: string
  icon: typeof MessageSquare
}

const NAV_ITEMS: NavItem[] = [
  { id: 'ask', label: 'Ask', icon: MessageSquare },
  { id: 'documents', label: 'Documents', icon: FileText },
  { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
  { id: 'traces', label: 'Traces', icon: Activity },
]

interface SidebarProps {
  active: Page
  onNavigate: (page: Page) => void
  health: HealthState
  mobileOpen: boolean
  onCloseMobile: () => void
}

export function Sidebar({ active, onNavigate, health, mobileOpen, onCloseMobile }: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <button
          type="button"
          aria-label="Close navigation"
          onClick={onCloseMobile}
          className="fixed inset-0 z-30 bg-black/60 md:hidden"
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-border bg-panel transition-transform duration-200 md:static md:z-auto md:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 shrink-0 items-center justify-between gap-2 border-b border-border px-5">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-accent/25 bg-accent/10 text-accent">
              <Sparkles size={17} strokeWidth={1.8} />
            </span>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold tracking-tight text-text">Nexora</div>
              <div className="truncate text-[11px] text-muted">
                v{health.data?.version ?? '—'} · grounded answers
              </div>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close navigation"
            onClick={onCloseMobile}
            className="rounded-md p-1 text-muted hover:bg-raised hover:text-text md:hidden"
          >
            <X size={16} />
          </button>
        </div>

        <nav className="px-3 py-4" aria-label="Main navigation">
          <div className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-widest text-muted/70">
            Workspace
          </div>
          <ul className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const selected = item.id === active
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => {
                      onNavigate(item.id)
                      onCloseMobile()
                    }}
                    aria-current={selected ? 'page' : undefined}
                    className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition-colors ${
                      selected
                        ? 'bg-raised text-text ring-1 ring-inset ring-border'
                        : 'text-muted hover:bg-raised/60 hover:text-text'
                    }`}
                  >
                    <Icon
                      size={16}
                      strokeWidth={1.8}
                      className={selected ? 'text-accent' : 'text-muted'}
                    />
                    {item.label}
                  </button>
                </li>
              )
            })}
          </ul>
        </nav>

        <div className="mt-auto p-3">
          <HealthPanel health={health} />
        </div>
      </aside>
    </>
  )
}
