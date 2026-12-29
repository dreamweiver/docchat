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

  it('renders assistant markdown as formatted HTML, not raw text', () => {
    const message: ChatMessage = {
      id: 'a1',
      role: 'assistant',
      content: 'The price is **15000 KRW**',
      citations: [],
    }
    const { container } = render(<MessageBubble message={message} />)

    // The ** markers are parsed away into a <strong>, not shown literally.
    const strong = container.querySelector('strong')
    expect(strong?.textContent).toBe('15000 KRW')
    expect(container.textContent).not.toContain('**')
  })

  it('does NOT parse markdown in a user message (kept as plain text)', () => {
    const message: ChatMessage = { id: 'u1', role: 'user', content: 'what about **bold**?' }
    const { container } = render(<MessageBubble message={message} />)

    // User input is rendered verbatim — the literal ** stays, no <strong>.
    expect(screen.getByText('what about **bold**?')).toBeInTheDocument()
    expect(container.querySelector('strong')).toBeNull()
  })

  it('renders a local time when createdAt is set', () => {
    const at = new Date()
    at.setHours(14, 5, 0, 0)
    const message: ChatMessage = {
      id: 'u1',
      role: 'user',
      content: 'hi',
      createdAt: at.getTime(),
    }
    render(<MessageBubble message={message} />)

    const expected = at.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    expect(screen.getByText(expected)).toBeInTheDocument()
  })

  it('renders no time for a message without createdAt (old restored turn)', () => {
    const message: ChatMessage = { id: 'u1', role: 'user', content: 'hi' }
    const { container } = render(<MessageBubble message={message} />)

    // Only the content node; no trailing time span.
    expect(container.querySelector('.tabular-nums')).toBeNull()
  })

  it('never shows the loader for a user message', () => {
    const message: ChatMessage = { id: 'u1', role: 'user', content: 'My question' }
    render(<MessageBubble message={message} />)

    expect(screen.getByText('My question')).toBeInTheDocument()
    expect(screen.queryByText('Preparing answer…')).not.toBeInTheDocument()
  })
})
