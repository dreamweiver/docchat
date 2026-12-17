/** Fetches public backend config (e.g. retention window) once on mount. */

import { useEffect, useState } from 'react'
import { fetchConfig } from '@/lib/api'
import type { AppConfig } from '@/lib/types'

export function useConfig(): AppConfig | null {
  const [config, setConfig] = useState<AppConfig | null>(null)

  useEffect(() => {
    let active = true
    fetchConfig()
      .then((c) => {
        if (active) setConfig(c)
      })
      .catch(() => {
        // Non-fatal: UI falls back to a sensible default message.
      })
    return () => {
      active = false
    }
  }, [])

  return config
}
