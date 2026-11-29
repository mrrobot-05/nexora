type Tone = 'accent' | 'warning' | 'danger' | 'muted' | 'info'

const TONES: Record<Tone, string> = {
  accent: 'border-accent/30 bg-accent/10 text-accent',
  warning: 'border-warning/30 bg-warning/10 text-warning',
  danger: 'border-danger/30 bg-danger/10 text-danger',
  muted: 'border-border bg-raised text-muted',
  info: 'border-border bg-raised text-text/80',
}

export function StatusBadge({
  label,
  tone,
  title,
}: {
  label: string
  tone: Tone
  title?: string
}) {
  return (
    <span
      title={title}
      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium ${TONES[tone]}`}
    >
      <span className="h-1 w-1 rounded-full bg-current" aria-hidden="true" />
      {label}
    </span>
  )
}

export function documentTone(status: string): Tone {
  if (status === 'ready') return 'accent'
  if (status === 'failed') return 'danger'
  if (status === 'processing') return 'info'
  return 'warning'
}

export function runTone(status: string | null | undefined): Tone {
  if (!status || status === 'complete') return 'accent'
  if (status === 'running') return 'info'
  if (status === 'failed') return 'danger'
  return 'muted'
}
