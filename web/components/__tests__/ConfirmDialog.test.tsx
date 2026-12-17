import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ConfirmDialog } from '@/components/ConfirmDialog'

const baseProps = {
  open: true,
  title: 'Clear this document?',
  message: 'This removes it from the server.',
  onConfirm: () => {},
  onCancel: () => {},
}

describe('ConfirmDialog', () => {
  it('does not show content when closed', () => {
    render(<ConfirmDialog {...baseProps} open={false} />)
    // Portal renders to document.body; when closed, the title must not be present.
    expect(screen.queryByText('Clear this document?')).not.toBeInTheDocument()
  })

  it('shows title and message when open', () => {
    render(<ConfirmDialog {...baseProps} />)
    expect(screen.getByText('Clear this document?')).toBeInTheDocument()
    expect(screen.getByText('This removes it from the server.')).toBeInTheDocument()
  })

  it('calls onConfirm when the confirm button is clicked', async () => {
    const onConfirm = vi.fn()
    render(<ConfirmDialog {...baseProps} confirmLabel="Clear document" onConfirm={onConfirm} />)
    await userEvent.click(screen.getByRole('button', { name: 'Clear document' }))
    expect(onConfirm).toHaveBeenCalledOnce()
  })

  it('calls onCancel when the cancel button is clicked', async () => {
    const onCancel = vi.fn()
    render(<ConfirmDialog {...baseProps} onCancel={onCancel} />)
    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onCancel).toHaveBeenCalledOnce()
  })
})
