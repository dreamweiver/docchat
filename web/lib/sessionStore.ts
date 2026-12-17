/**
 * Swappable client-side session persistence.
 *
 * Stores only a small amount of text — the active document id and the chat
 * history — so the browser can restore a session after an accidental tab close.
 * The PDF itself is never stored client-side (it lives, briefly, server-side).
 *
 * Backed by localStorage today. Because all access goes through save/load/clear,
 * swapping to IndexedDB later (if we ever store large client-side data) is a
 * single-file change — nothing else imports the storage API directly.
 */

import type { ChatMessage } from '@/lib/types'

const STORAGE_KEY = 'docchat.session.v1'

/** Cap retained history so storage can never silently bloat past the quota. */
const MAX_MESSAGES = 100

export interface PersistedSession {
  documentId: string
  numChunks: number
  messages: ChatMessage[]
}

export function saveSession(session: PersistedSession): void {
  if (typeof window === 'undefined') return
  const trimmed: PersistedSession = {
    ...session,
    messages: session.messages.slice(-MAX_MESSAGES),
  }
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed))
  } catch {
    // Quota exceeded or storage unavailable (e.g. private mode) — non-fatal.
    // The session simply won't be restorable; the app keeps working.
  }
}

export function loadSession(): PersistedSession | null {
  if (typeof window === 'undefined') return null
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as PersistedSession
    if (!parsed.documentId) return null
    return parsed
  } catch {
    return null
  }
}

export function clearSession(): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.removeItem(STORAGE_KEY)
  } catch {
    // ignore
  }
}
