import { afterEach, describe, expect, it } from 'vitest'
import { clearSession, loadSession, saveSession } from '@/lib/sessionStore'
import type { ChatMessage } from '@/lib/types'

const msg = (id: string): ChatMessage => ({ id, role: 'user', content: `q${id}` })

afterEach(() => {
  window.localStorage.clear()
})

describe('sessionStore', () => {
  it('returns null when nothing is saved', () => {
    expect(loadSession()).toBeNull()
  })

  it('round-trips a saved session', () => {
    saveSession({ documentId: 'doc-1', numChunks: 3, messages: [msg('1'), msg('2')] })
    const loaded = loadSession()
    expect(loaded?.documentId).toBe('doc-1')
    expect(loaded?.numChunks).toBe(3)
    expect(loaded?.messages).toHaveLength(2)
  })

  it('caps stored history to the most recent messages', () => {
    const many = Array.from({ length: 150 }, (_, i) => msg(String(i)))
    saveSession({ documentId: 'doc-1', numChunks: 1, messages: many })
    const loaded = loadSession()
    expect(loaded?.messages).toHaveLength(100)
    // Keeps the most recent, so the last message survives.
    expect(loaded?.messages.at(-1)?.id).toBe('149')
  })

  it('clears a saved session', () => {
    saveSession({ documentId: 'doc-1', numChunks: 1, messages: [] })
    clearSession()
    expect(loadSession()).toBeNull()
  })

  it('returns null for corrupt stored JSON', () => {
    window.localStorage.setItem('docchat.session.v1', '{not valid json')
    expect(loadSession()).toBeNull()
  })
})
