import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MessageBubble } from '@/components/MessageBubble'
import type { ChatMessage } from '@/lib/types'

describe('MessageBubble', () => {
  it('shows a preparing loader for an assistant message with no content yet', () => {
    const message: ChatMessage = { id: 'a1', role: 'assistant', content: '', citations: [] }
    render(<MessageBubble message={message} />)

    // Visible status text (the sr-only spinner label also contains "preparing",
    // so match the ellipsis-suffixed visible copy specifically).
    expect(screen.getByText('Preparing answer…')).toBeInTheDocument()
    expect(screen.getByRole('status')).toBeInTheDocument() // accessible spinner
  })

  it('shows streamed content (not the loader) once tokens arrive', () => {
    const message: ChatMessage = {
      id: 'a1',
      role: 'assistant',
      content: 'Hello there',
      citations: [],
    }
    render(<MessageBubble message={message} />)

    expect(screen.getByText('Hello there')).toBeInTheDocument()
    expect(screen.queryByText('Preparing answer…')).not.toBeInTheDocument()
  })

  it('never shows the loader for a user message', () => {
    const message: ChatMessage = { id: 'u1', role: 'user', content: 'My question' }
    render(<MessageBubble message={message} />)

    expect(screen.getByText('My question')).toBeInTheDocument()
    expect(screen.queryByText('Preparing answer…')).not.toBeInTheDocument()
  })
})
