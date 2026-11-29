import type { LucideIcon } from 'lucide-react'
import { FlaskConical } from 'lucide-react'

interface ComingSoonProps {
  icon: LucideIcon
  title: string
  description: string
  command: string
  features: string[]
}

/**
 * Phase 1 keeps navigation honest: the routes exist and explain the work that
 * is planned, rather than presenting an incomplete control surface as finished.
 */
export function ComingSoon({ icon: Icon, title, description, command, features }: ComingSoonProps) {
  return (
    <div className="px-4 py-8 sm:px-6 sm:py-12">
      <div className="mx-auto max-w-3xl">
        <div className="rounded-2xl border border-border bg-panel p-6 sm:p-8">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/25 bg-accent/10 text-accent">
            <Icon size={19} strokeWidth={1.8} />
          </div>
          <div className="mt-4 flex items-center gap-2">
            <h2 className="text-base font-semibold text-text">{title}</h2>
            <span className="rounded-full border border-border bg-raised px-2 py-0.5 text-[10px] uppercase tracking-wide text-muted">
              Planned
            </span>
          </div>
          <p className="mt-1.5 max-w-xl text-sm leading-relaxed text-muted">{description}</p>

          <div className="mt-5 rounded-lg border border-border bg-raised/60 p-3">
            <div className="mb-1.5 text-[11px] uppercase tracking-wide text-muted">
              Available now from the command line
            </div>
            <code className="font-mono text-xs text-accent">{command}</code>
          </div>

          <ul className="mt-5 space-y-2">
            {features.map((feature) => (
              <li key={feature} className="flex items-start gap-2 text-xs text-muted">
                <FlaskConical size={12} strokeWidth={1.8} className="mt-0.5 shrink-0 text-muted/70" />
                {feature}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  )
}
