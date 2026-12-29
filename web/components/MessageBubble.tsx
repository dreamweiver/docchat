'use client'

import { memo } from 'react'
import { ActivityDot } from '@/components/ActivityDot'
import { AgentSteps } from '@/components/AgentSteps'
import { Citations } from '@/components/Citations'
import { Markdown } from '@/components/Markdown'
import { TypingIndicator } from '@/components/TypingIndicator'
import type { ChatMessage } from '@/lib/types'

interface MessageBubbleProps {
  message: ChatMessage
  /** True for the assistant turn currently being generated — shows a live dot. */
  active?: boolean
}

/** Local HH:MM for a message's createdAt, or null if unset (old restored turns). */
function formatTime(createdAt?: number): string | null {
  if (!createdAt) return null
  return new Date(createdAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** A single chat turn. Memoized so streaming one message doesn't re-render the rest. */
function MessageBubbleComponent({ message, active = false }: MessageBubbleProps) {
  const isUser = message.role === 'user'
  const steps = message.steps ?? []
  const time = formatTime(message.createdAt)
  // Assistant bubble with no content and no agent steps yet = answer is being
  // prepared (awaiting the first token/step). Show a loader. Once steps appear,
  // they convey progress, so the loader is no longer needed.
  const isPreparing = !isUser && message.content.length === 0 && steps.length === 0

  return (
    <div className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}>
      <div className={`flex items-center gap-2 ${isUser ? 'flex-row-reverse' : ''}`}>
        <div
          className={
            isUser
              ? 'bg-primary text-primary-foreground max-w-[85%] rounded-2xl rounded-br-sm px-3 py-1.5 text-sm leading-normal break-words sm:max-w-[80%] sm:px-3.5 sm:py-2 sm:leading-relaxed'
              : 'bg-muted text-foreground border-primary/40 max-w-[92%] rounded-2xl rounded-bl-sm border-l-2 px-3 py-2 sm:max-w-[85%] sm:px-3.5 sm:py-2.5'
          }
        >
          {!isUser && steps.length > 0 ? <AgentSteps steps={steps} /> : null}
          {isPreparing ? (
            <TypingIndicator />
          ) : message.content.length > 0 ? (
            isUser ? (
              <p className="whitespace-pre-wrap">{message.content}</p>
            ) : (
              <Markdown>{message.content}</Markdown>
            )
          ) : null}
          {!isUser && message.citations ? <Citations citations={message.citations} /> : null}
        </div>
        {/* Live "working" dots to the right of the assistant turn being generated. */}
        {!isUser && active ? (
          <span className="shrink-0">
            <ActivityDot active />
          </span>
        ) : null}
      </div>
      {time ? (
        <time
          className="text-muted-foreground mt-1 px-1 text-[0.7rem] tabular-nums"
          dateTime={message.createdAt ? new Date(message.createdAt).toISOString() : undefined}
          aria-label={`${isUser ? 'Sent' : 'Replied'} at ${time}`}
        >
          {time}
        </time>
      ) : null}
    </div>
  )
}

export const MessageBubble = memo(MessageBubbleComponent)
