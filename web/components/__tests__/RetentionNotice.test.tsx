import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { RetentionNotice } from '@/components/RetentionNotice'

describe('RetentionNotice', () => {
  it('shows the retention window when known', () => {
    render(<RetentionNotice retentionHours={24} />)
    expect(screen.getByText(/deleted 24 hours after upload/i)).toBeInTheDocument()
  })

  it('falls back to a generic message when the window is unknown', () => {
    render(<RetentionNotice retentionHours={null} />)
    expect(screen.getByText(/deleted after a set period/i)).toBeInTheDocument()
  })
})
