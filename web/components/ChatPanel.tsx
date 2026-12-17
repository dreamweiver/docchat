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
          <p className="text-muted-foreground text-center text-sm">
            Ask a question about the document.
          </p>
        ) : (
          messages.map((m) => <MessageBubble key={m.id} message={m} />)
        )}
        <div ref={bottomRef} />
      </div>

      {error ? <p className="text-destructive px-4 pb-2 text-sm">{error}</p> : null}

      <div className="border-border flex gap-2 border-t p-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          placeholder="Ask about the document…"
          disabled={isStreaming}
          className="border-input bg-background focus:border-ring focus:ring-ring/50 disabled:bg-muted flex-1 rounded-lg border px-3 py-2 text-sm outline-none focus:ring-[3px]"
        />
        <Button onClick={handleSend} disabled={isStreaming || !input.trim()}>
          {isStreaming ? 'Thinking…' : 'Send'}
        </Button>
      </div>
    </div>
  )
}
