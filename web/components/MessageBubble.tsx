'use client'

import { memo } from 'react'
import { Citations } from '@/components/Citations'
import { TypingIndicator } from '@/components/TypingIndicator'
import type { ChatMessage } from '@/lib/types'

interface MessageBubbleProps {
  message: ChatMessage
}

/** A single chat turn. Memoized so streaming one message doesn't re-render the rest. */
function MessageBubbleComponent({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user'
  // Assistant bubble with no content yet = answer is being prepared (awaiting
  // the first streamed token). Show a loader instead of a static placeholder.
  const isPreparing = !isUser && message.content.length === 0

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[80%] rounded-2xl px-4 py-2.5 ${
          isUser ? 'bg-primary text-primary-foreground' : 'bg-muted text-foreground'
        }`}
      >
        {isPreparing ? (
          <TypingIndicator />
        ) : (
          <p className="text-sm leading-relaxed whitespace-pre-wrap">{message.content}</p>
        )}
        {!isUser && message.citations ? <Citations citations={message.citations} /> : null}
      </div>
    </div>
  )
}

export const MessageBubble = memo(MessageBubbleComponent)
