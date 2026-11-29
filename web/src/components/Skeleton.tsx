/** Small, quiet loading placeholders used while API requests are in flight. */

export function SkeletonLine({ className = '' }: { className?: string }) {
  return <div className={`nx-skeleton h-3 rounded ${className}`} aria-hidden="true" />
}

export function SkeletonCard({ lines = 3 }: { lines?: number }) {
  return (
    <div className="rounded-xl border border-border bg-panel p-4" aria-hidden="true">
      <SkeletonLine className="w-1/3" />
      <div className="mt-4 space-y-2.5">
        {Array.from({ length: lines }, (_, index) => (
          <SkeletonLine key={index} className={index % 2 === 0 ? 'w-full' : 'w-4/5'} />
        ))}
      </div>
    </div>
  )
}

export function SkeletonRows({ rows = 5 }: { rows?: number }) {
  return (
    <div className="space-y-2" role="status" aria-label="Loading rows">
      {Array.from({ length: rows }, (_, index) => (
        <div key={index} className="flex items-center gap-4 rounded-lg border border-border bg-panel px-4 py-3">
          <SkeletonLine className="h-4 w-8 shrink-0" />
          <SkeletonLine className="flex-1" />
          <SkeletonLine className="w-16" />
          <SkeletonLine className="w-12" />
          <SkeletonLine className="w-20" />
        </div>
      ))}
      <span className="sr-only">Loading…</span>
    </div>
  )
}
