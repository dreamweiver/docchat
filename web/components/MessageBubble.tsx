'use client'

import { memo } from 'react'
import { AgentSteps } from '@/components/AgentSteps'
import { Citations } from '@/components/Citations'
import { TypingIndicator } from '@/components/TypingIndicator'
import type { ChatMessage } from '@/lib/types'

interface MessageBubbleProps {
  message: ChatMessage
}

/** A single chat turn. Memoized so streaming one message doesn't re-render the rest. */
function MessageBubbleComponent({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user'
  const steps = message.steps ?? []
  // Assistant bubble with no content and no agent steps yet = answer is being
  // prepared (awaiting the first token/step). Show a loader. Once steps appear,
  // they convey progress, so the loader is no longer needed.
  const isPreparing = !isUser && message.content.length === 0 && steps.length === 0

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[80%] rounded-2xl px-4 py-2.5 ${
          isUser ? 'bg-primary text-primary-foreground' : 'bg-muted text-foreground'
        }`}
      >
        {!isUser && steps.length > 0 ? <AgentSteps steps={steps} /> : null}
        {isPreparing ? (
          <TypingIndicator />
        ) : message.content.length > 0 ? (
          <p className="text-sm leading-relaxed whitespace-pre-wrap">{message.content}</p>
        ) : null}
        {!isUser && message.citations ? <Citations citations={message.citations} /> : null}
      </div>
    </div>
  )
}

export const MessageBubble = memo(MessageBubbleComponent)
