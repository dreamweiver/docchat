import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { IndexingLoader } from '@/components/IndexingLoader'

describe('IndexingLoader', () => {
  it('shows an indexing message and sets expectations for large PDFs', () => {
    render(<IndexingLoader />)
    expect(screen.getByText(/indexing your document/i)).toBeInTheDocument()
    expect(screen.getByText(/larger pdfs take longer/i)).toBeInTheDocument()
  })

  it('exposes an accessible busy/status state', () => {
    const { container } = render(<IndexingLoader />)
    // aria-busy on the container and a role=status spinner for screen readers.
    expect(container.querySelector('[aria-busy="true"]')).not.toBeNull()
    expect(screen.getByRole('status')).toBeInTheDocument()
  })
})
