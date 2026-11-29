export function confidenceLabel(value: number): 'Low' | 'Medium' | 'High' {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100)
  return pct < 40 ? 'Low' : pct < 70 ? 'Medium' : 'High'
}

export function ConfidenceMeter({ value }: { value: number }) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0))
  const pct = Math.round(clamped * 100)
  const label = confidenceLabel(clamped)
  const color = pct < 40 ? '#F87171' : pct < 70 ? '#FBBF24' : '#2DD4BF'

  return (
    <div className="flex items-center gap-3">
      <div
        className="h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-raised"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label={`Confidence ${pct}%`}
      >
        <div
          className="h-full rounded-full transition-[width] duration-300"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <span className="shrink-0 text-[11px] text-muted">
        Confidence
        <span className="ml-1.5 font-medium" style={{ color }}>
          {label} · {pct}%
        </span>
      </span>
    </div>
  )
}
