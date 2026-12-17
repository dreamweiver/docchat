/**
 * Session orchestration: the single source of truth for an active DocChat
 * session (the ingested document + its chat messages), with client-side
 * persistence so an accidental tab close can be resumed.
 *
 * - On mount: restore a persisted session, but only after confirming the
 *   document still exists server-side (it may have been cleared or expired by
 *   the 24h TTL sweep). A stale session is discarded.
 * - On change: persist document + messages via the swappable sessionStore.
 * - clear(): delete the document server-side and wipe local state + storage.
 *
 * There is intentionally no tab-close auto-delete: resuming after a misclick is
 * worth more than deleting a few hours early, and the TTL sweep is the backstop.
 */

import { useCallback, useEffect, useState } from 'react'
import { deleteDocument, documentExists, ingestPdf } from '@/lib/api'
import { clearSession, loadSession, saveSession } from '@/lib/sessionStore'
import type { ChatMessage } from '@/lib/types'

type SessionStatus = 'restoring' | 'idle' | 'uploading' | 'ready' | 'error'

interface UseSessionResult {
  status: SessionStatus
  documentId: string | null
  numChunks: number
  messages: ChatMessage[]
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>
  error: string | null
  ingest: (file: File) => Promise<void>
  clear: () => Promise<void>
}

export function useSession(): UseSessionResult {
  const [status, setStatus] = useState<SessionStatus>('restoring')
  const [documentId, setDocumentId] = useState<string | null>(null)
  const [numChunks, setNumChunks] = useState(0)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [error, setError] = useState<string | null>(null)

  // Restore on mount (validate the saved document still exists server-side).
  useEffect(() => {
    let active = true

    const restore = async () => {
      const saved = loadSession()
      if (!saved) {
        if (active) setStatus('idle')
        return
      }
      const exists = await documentExists(saved.documentId)
      if (!active) return
      if (exists) {
        setDocumentId(saved.documentId)
        setNumChunks(saved.numChunks)
        setMessages(saved.messages)
        setStatus('ready')
      } else {
        clearSession()
        setStatus('idle')
      }
    }

    void restore()
    return () => {
      active = false
    }
  }, [])

  // Persist whenever a ready session changes.
  useEffect(() => {
    if (status === 'ready' && documentId) {
      saveSession({ documentId, numChunks, messages })
    }
  }, [status, documentId, numChunks, messages])

  const ingest = useCallback(async (file: File) => {
    setStatus('uploading')
    setError(null)
    try {
      const res = await ingestPdf(file)
      setDocumentId(res.document_id)
      setNumChunks(res.num_chunks)
      setMessages([])
      setStatus('ready')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed')
      setStatus('error')
    }
  }, [])

  const clear = useCallback(async () => {
    const current = documentId
    setDocumentId(null)
    setNumChunks(0)
    setMessages([])
    setError(null)
    setStatus('idle')
    clearSession()
    if (current) {
      try {
        await deleteDocument(current)
      } catch {
        // Non-fatal: the TTL sweep will remove it eventually.
      }
    }
  }, [documentId])

  return { status, documentId, numChunks, messages, setMessages, error, ingest, clear }
}
