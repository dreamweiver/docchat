/** State machine for uploading/ingesting a PDF. */

import { useCallback, useState } from 'react'
import { ingestPdf } from '@/lib/api'
import type { IngestResult } from '@/lib/types'

type IngestStatus = 'idle' | 'uploading' | 'ready' | 'error'

interface UseIngestResult {
  status: IngestStatus
  result: IngestResult | null
  error: string | null
  ingest: (file: File) => Promise<void>
  reset: () => void
}

export function useIngest(): UseIngestResult {
  const [status, setStatus] = useState<IngestStatus>('idle')
  const [result, setResult] = useState<IngestResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const ingest = useCallback(async (file: File) => {
    setStatus('uploading')
    setError(null)
    try {
      const res = await ingestPdf(file)
      setResult(res)
      setStatus('ready')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed')
      setStatus('error')
    }
  }, [])

  const reset = useCallback(() => {
    setStatus('idle')
    setResult(null)
    setError(null)
  }, [])

  return { status, result, error, ingest, reset }
}
