import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { Citations } from '@/components/Citations'

describe('Citations', () => {
  it('renders nothing when there are no citations', () => {
    const { container } = render(<Citations citations={[]} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('formats a single-page citation', () => {
    render(<Citations citations={[{ page_start: 4, page_end: 4, score: 0.8 }]} />)
    expect(screen.getByText('Page 4')).toBeInTheDocument()
  })

  it('formats a multi-page citation as a range', () => {
    render(<Citations citations={[{ page_start: 2, page_end: 5, score: 0.7 }]} />)
    expect(screen.getByText('Pages 2–5')).toBeInTheDocument()
  })
})
