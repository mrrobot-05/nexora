/** Presentation-only helpers shared by the Phase 2 pages. */

export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes)) return '—'
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value >= 10 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString([], {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function formatMs(value: unknown): string {
  const number = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(number)) return '—'
  return number >= 1000 ? `${(number / 1000).toFixed(2)} s` : `${number.toFixed(1)} ms`
}

export function formatMetric(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
}

export function formatCount(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? String(value) : '—'
}

/** `n_<metric>` counts are emitted by the backend aggregation for each metric. */
export function metricCount(metrics: Record<string, unknown>, name: string): number | null {
  const aliases = [`n_${name}`, `n_${name.replace(/@/g, '_at_')}`]
  for (const alias of aliases) {
    const value = metrics[alias]
    if (typeof value === 'number' && Number.isFinite(value)) return value
  }
  return null
}

export function excerpt(text: string | null | undefined, length = 160): string {
  const clean = (text ?? '').replace(/\s+/g, ' ').trim()
  return clean.length > length ? `${clean.slice(0, length)}…` : clean
}
