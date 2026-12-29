/**
 * Chat streaming orchestration. Controlled: the message list is owned by the
 * caller (so it can be persisted/restored); this hook only drives streaming —
 * appending tokens and citations to the in-flight assistant message.
 */

import { useCallback, useRef, useState } from 'react'
import { streamChat } from '@/lib/api'
import type { ChatMessage, ChatTurn } from '@/lib/types'

let idCounter = 0
const nextId = () => `m${Date.now()}_${++idCounter}`

/** Map full UI messages to the wire history shape (role + text only). */
function toHistory(messages: ChatMessage[]): ChatTurn[] {
  return messages.map((m) => ({ role: m.role, content: m.content }))
}

interface UseChatArgs {
  documentId: string | null
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>
}

interface UseChatResult {
  isStreaming: boolean
  error: string | null
  send: (question: string) => Promise<void>
}

export function useChat({ documentId, setMessages }: UseChatArgs): UseChatResult {
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const send = useCallback(
    async (question: string) => {
      if (!documentId || !question.trim() || isStreaming) return

      setError(null)
      const now = Date.now()
      const userMsg: ChatMessage = {
        id: nextId(),
        role: 'user',
        content: question,
        createdAt: now,
      }
      const assistantId = nextId()
      // Capture the history (turns before this question) while we append the new
      // pair, so what we send to the backend excludes the in-flight turn and
      // never races a stale closure over `messages`.
      let history: ChatTurn[] = []
      setMessages((prev) => {
        history = toHistory(prev)
        return [
          ...prev,
          userMsg,
          { id: assistantId, role: 'assistant', content: '', citations: [], createdAt: now },
        ]
      })
      setIsStreaming(true)

      const controller = new AbortController()
      abortRef.current = controller

      try {
        for await (const event of streamChat(documentId, question, history, controller.signal)) {
          if (event.type === 'step') {
            patch(setMessages, assistantId, (m) => ({
              ...m,
              steps: [...(m.steps ?? []), event.step],
            }))
          } else if (event.type === 'citations') {
            patch(setMessages, assistantId, (m) => ({ ...m, citations: event.citations }))
          } else if (event.type === 'token') {
            patch(setMessages, assistantId, (m) => ({ ...m, content: m.content + event.token }))
          }
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Chat failed')
      } finally {
        setIsStreaming(false)
        abortRef.current = null
      }
    },
    [documentId, isStreaming, setMessages],
  )

  return { isStreaming, error, send }
}

/** Immutably update the single message with the given id. */
function patch(
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>,
  id: string,
  update: (m: ChatMessage) => ChatMessage,
): void {
  setMessages((prev) => prev.map((m) => (m.id === id ? update(m) : m)))
}
