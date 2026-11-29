import { Boxes, Cpu, Database, Server } from 'lucide-react'

import type { HealthState } from '../hooks/useHealth'

function dotClass(state: 'ok' | 'warning' | 'muted'): string {
  return state === 'ok'
    ? 'bg-accent'
    : state === 'warning'
      ? 'bg-warning'
      : 'bg-muted/40'
}

export function HealthPanel({ health }: { health: HealthState }) {
  const { connection, data } = health
  const providers = data?.llm?.available ?? []
  const primary = data?.llm?.primary

  const statusLabel =
    connection === 'ok'
      ? 'Operational'
      : connection === 'degraded'
        ? 'Degraded'
        : connection === 'loading'
          ? 'Checking…'
          : 'Unreachable'

  return (
    <div className="rounded-xl border border-border bg-panel p-3.5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-muted">
          <Server size={13} strokeWidth={1.8} />
          System health
        </div>
        <span
          className={`inline-flex items-center gap-1.5 text-xs ${
            connection === 'ok' ? 'text-accent' : connection === 'degraded' ? 'text-warning' : 'text-muted'
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${dotClass(
              connection === 'ok' ? 'ok' : connection === 'degraded' ? 'warning' : 'muted',
            )}`}
          />
          {statusLabel}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-lg border border-border bg-raised/60 px-2.5 py-2">
          <div className="flex items-center gap-1.5 text-[11px] text-muted">
            <Database size={12} strokeWidth={1.8} />
            Documents
          </div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-text">
            {data ? data.documents : '—'}
          </div>
        </div>
        <div className="rounded-lg border border-border bg-raised/60 px-2.5 py-2">
          <div className="flex items-center gap-1.5 text-[11px] text-muted">
            <Boxes size={12} strokeWidth={1.8} />
            Chunks
          </div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-text">
            {data ? data.chunks : '—'}
          </div>
        </div>
      </div>

      <div className="mt-3 flex items-center justify-between gap-2 text-xs">
        <span className="flex items-center gap-1.5 text-muted">
          <Cpu size={12} strokeWidth={1.8} />
          Embedder
        </span>
        <span className="truncate font-mono text-text/90">{data?.embedder ?? '—'}</span>
      </div>

      <div className="mt-3 border-t border-border pt-3">
        <div className="mb-2 text-[11px] uppercase tracking-wide text-muted">Providers</div>
        {providers.length === 0 ? (
          <p className="text-xs text-muted">None reported</p>
        ) : (
          <ul className="space-y-1.5">
            {providers.map((name) => (
              <li key={name} className="flex items-center justify-between gap-2 text-xs">
                <span className="flex min-w-0 items-center gap-2">
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotClass(
                      name === primary ? 'ok' : 'muted',
                    )}`}
                  />
                  <span className="truncate text-text/90">{name}</span>
                </span>
                {name === primary && (
                  <span className="rounded border border-accent/30 bg-accent/10 px-1.5 py-0.5 text-[10px] text-accent">
                    primary
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>

      {health.error && connection === 'offline' && (
        <p className="mt-3 border-t border-border pt-3 text-[11px] leading-relaxed text-danger/90">
          {health.error}
        </p>
      )}
    </div>
  )
}
