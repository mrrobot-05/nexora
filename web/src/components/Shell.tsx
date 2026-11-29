import type { ReactNode } from 'react'

import type { HealthState } from '../hooks/useHealth'
import type { Page } from '../types'
import { Sidebar } from './Sidebar'
import { TopBar } from './TopBar'

interface ShellProps {
  page: Page
  onNavigate: (page: Page) => void
  health: HealthState
  mobileNavOpen: boolean
  onToggleMobileNav: (open: boolean) => void
  children: ReactNode
}

export function Shell({
  page,
  onNavigate,
  health,
  mobileNavOpen,
  onToggleMobileNav,
  children,
}: ShellProps) {
  return (
    <div className="flex min-h-screen bg-bg">
      <Sidebar
        active={page}
        onNavigate={onNavigate}
        health={health}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => onToggleMobileNav(false)}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar page={page} health={health} onOpenMobileNav={() => onToggleMobileNav(true)} />
        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  )
}
