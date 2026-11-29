import { AlertCircle, AlertTriangle, Info, ShieldAlert } from 'lucide-react'

import { describeError, type ApiError } from '../api'

export function ErrorAlert({ error }: { error: ApiError }) {
  const { title, message, hint } = describeError(error)
  const isRateLimit = error.status === 429 || error.code === 'rate_limited'
  const isValidation = error.status === 422 || error.code === 'validation_error'
  const Icon = isValidation ? AlertCircle : isRateLimit ? ShieldAlert : AlertTriangle

  return (
    <div
      role="alert"
      className="rounded-xl border border-danger/30 bg-danger/[0.07] p-3.5 text-sm"
    >
      <div className="flex items-start gap-2.5">
        <Icon size={16} strokeWidth={1.9} className="mt-0.5 shrink-0 text-danger" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-text">{title}</span>
            <span className="rounded border border-danger/25 bg-danger/10 px-1.5 py-0.5 font-mono text-[10px] text-danger/90">
              {error.code}
            </span>
          </div>
          <p className="mt-1.5 leading-relaxed text-text/80">{message}</p>
          {hint && (
            <p className="mt-1.5 flex items-start gap-1.5 text-xs leading-relaxed text-muted">
              <Info size={12} strokeWidth={1.8} className="mt-0.5 shrink-0" />
              {hint}
            </p>
          )}
        </div>
      </div>
    </div>
  )
}
