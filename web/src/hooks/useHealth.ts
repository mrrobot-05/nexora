import { useCallback, useEffect, useRef, useState } from 'react'

import { getHealth } from '../api'
import type { ConnectionState, HealthResponse } from '../types'

const POLL_INTERVAL_MS = 15_000

export interface HealthState {
  connection: ConnectionState
  data: HealthResponse | null
  error: string | null
  lastChecked: Date | null
  refresh: () => void
}

export function useHealth(): HealthState {
  const [connection, setConnection] = useState<ConnectionState>('loading')
  const [data, setData] = useState<HealthResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [lastChecked, setLastChecked] = useState<Date | null>(null)
  const [nonce, setNonce] = useState(0)
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const load = useCallback(async () => {
    try {
      const result = await getHealth()
      if (!mounted.current) return
      setData(result.data)
      setConnection(result.degraded ? 'degraded' : 'ok')
      setError(null)
      setLastChecked(new Date())
    } catch (cause) {
      if (!mounted.current) return
      setConnection('offline')
      setError(cause instanceof Error ? cause.message : 'Health check failed')
      setLastChecked(new Date())
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(() => void load(), POLL_INTERVAL_MS)
    return () => window.clearInterval(timer)
  }, [load, nonce])

  const refresh = useCallback(() => setNonce((value) => value + 1), [])

  return { connection, data, error, lastChecked, refresh }
}
