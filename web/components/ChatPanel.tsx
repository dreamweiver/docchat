'use client'

import { useEffect, useRef, useState } from 'react'
import { MessageBubble } from '@/components/MessageBubble'
import { useChat } from '@/hooks/useChat'

interface ChatPanelProps {
  documentId: string
}

/** The chat surface: message list + input. Owns no transport logic (see useChat). */
export function ChatPanel({ documentId }: ChatPanelProps) {
  const { messages, isStreaming, error, send } = useChat(documentId)
  const [input, setInput] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const handleSend = () => {
    const q = input.trim()
    if (!q || isStreaming) return
    setInput('')
    void send(q)
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {messages.length === 0 ? (
          <p className="text-center text-sm text-gray-400">Ask a question about the document.</p>
        ) : (
          messages.map((m) => <MessageBubble key={m.id} message={m} />)
        )}
        <div ref={bottomRef} />
      </div>

      {error ? <p className="px-4 pb-2 text-sm text-red-600">{error}</p> : null}

      <div className="flex gap-2 border-t border-gray-200 p-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          placeholder="Ask about the document…"
          disabled={isStreaming}
          className="flex-1 rounded-lg border border-gray-300 px-3 py-2 text-sm outline-none focus:border-emerald-500 disabled:bg-gray-50"
        />
        <button
          type="button"
          onClick={handleSend}
          disabled={isStreaming || !input.trim()}
          className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-700 disabled:opacity-50"
        >
          {isStreaming ? 'Thinking…' : 'Send'}
        </button>
      </div>
    </div>
  )
}
