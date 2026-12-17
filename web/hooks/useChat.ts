/**
 * Chat state + streaming orchestration. Owns the message list and consumes the
 * api `streamChat` generator, appending tokens to the in-flight assistant
 * message. Components read `messages` / `isStreaming` and call `send`.
 */

import { useCallback, useRef, useState } from 'react'
import { streamChat } from '@/lib/api'
import type { ChatMessage } from '@/lib/types'

let idCounter = 0
const nextId = () => `m${++idCounter}`

interface UseChatResult {
  messages: ChatMessage[]
  isStreaming: boolean
  error: string | null
  send: (question: string) => Promise<void>
}

export function useChat(documentId: string | null): UseChatResult {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const send = useCallback(
    async (question: string) => {
      if (!documentId || !question.trim() || isStreaming) return

      setError(null)
      const userMsg: ChatMessage = { id: nextId(), role: 'user', content: question }
      const assistantId = nextId()
      setMessages((prev) => [
        ...prev,
        userMsg,
        { id: assistantId, role: 'assistant', content: '', citations: [] },
      ])
      setIsStreaming(true)

      const controller = new AbortController()
      abortRef.current = controller

      try {
        for await (const event of streamChat(documentId, question, controller.signal)) {
          if (event.type === 'citations') {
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
    [documentId, isStreaming],
  )

  return { messages, isStreaming, error, send }
}

/** Immutably update the single message with the given id. */
function patch(
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>,
  id: string,
  update: (m: ChatMessage) => ChatMessage,
): void {
  setMessages((prev) => prev.map((m) => (m.id === id ? update(m) : m)))
}
