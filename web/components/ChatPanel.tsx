'use client'

import { useEffect, useRef, useState } from 'react'
import { MessageBubble } from '@/components/MessageBubble'
import { Button } from '@/components/ui/button'
import { useChat } from '@/hooks/useChat'
import type { ChatMessage } from '@/lib/types'

interface ChatPanelProps {
  documentId: string
  messages: ChatMessage[]
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>
}

/** The chat surface: message list + input. Owns no transport logic (see useChat). */
export function ChatPanel({ documentId, messages, setMessages }: ChatPanelProps) {
  const { isStreaming, error, send } = useChat({ documentId, setMessages })
  const [input, setInput] = useState('')
  const listRef = useRef<HTMLDivElement>(null)

  // Keep the newest message in view by scrolling the LIST container itself, not
  // scrollIntoView on a sentinel — the latter can bubble to the page in the
  // fixed-height shell and jump the whole layout to the top.
  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages])

  const handleSend = () => {
    const q = input.trim()
    if (!q || isStreaming) return
    setInput('')
    void send(q)
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div ref={listRef} className="flex-1 space-y-2 overflow-y-auto p-2.5 sm:space-y-3 sm:p-4">
        {messages.length === 0 ? (
          <p className="text-muted-foreground py-8 text-center text-sm">
            Ask a question about the document.
          </p>
        ) : (
          messages.map((m, i) => (
            <MessageBubble
              key={m.id}
              message={m}
              active={isStreaming && i === messages.length - 1 && m.role === 'assistant'}
            />
          ))
        )}
      </div>

      {error ? <p className="text-destructive px-4 pb-2 text-sm">{error}</p> : null}

      <div className="border-border flex shrink-0 gap-2 border-t p-2.5 sm:p-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          placeholder="Ask about the document…"
          aria-label="Ask about the document"
          disabled={isStreaming}
          className="border-input bg-background focus:border-ring focus:ring-ring/50 disabled:bg-muted min-w-0 flex-1 rounded-lg border px-3 py-2 text-base outline-none focus:ring-[3px] sm:text-sm"
        />
        <Button onClick={handleSend} disabled={isStreaming || !input.trim()}>
          {isStreaming ? 'Thinking…' : 'Send'}
        </Button>
      </div>
    </div>
  )
}
