'use client'

import { memo } from 'react'
import { Citations } from '@/components/Citations'
import type { ChatMessage } from '@/lib/types'

interface MessageBubbleProps {
  message: ChatMessage
}

/** A single chat turn. Memoized so streaming one message doesn't re-render the rest. */
function MessageBubbleComponent({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[80%] rounded-2xl px-4 py-2.5 ${
          isUser ? 'bg-primary text-primary-foreground' : 'bg-muted text-foreground'
        }`}
      >
        <p className="text-sm leading-relaxed whitespace-pre-wrap">
          {message.content || (isUser ? '' : '…')}
        </p>
        {!isUser && message.citations ? <Citations citations={message.citations} /> : null}
      </div>
    </div>
  )
}

export const MessageBubble = memo(MessageBubbleComponent)
