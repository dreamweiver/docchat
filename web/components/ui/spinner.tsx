import { cn } from '@/lib/utils'

interface SpinnerProps {
  className?: string
  /** Accessible label announced to screen readers. */
  label?: string
}

/**
 * Minimal loading spinner using Tailwind's animate-spin (no custom CSS).
 * Presentational; size/color come from className (defaults to current text color).
 */
export function Spinner({ className, label = 'Loading' }: SpinnerProps) {
  return (
    <span role="status" aria-live="polite" className="inline-flex items-center">
      <svg
        className={cn('size-4 animate-spin text-current', className)}
        viewBox="0 0 24 24"
        fill="none"
        aria-hidden="true"
      >
        <circle
          className="opacity-25"
          cx="12"
          cy="12"
          r="10"
          stroke="currentColor"
          strokeWidth="4"
        />
        <path
          className="opacity-75"
          fill="currentColor"
          d="M4 12a8 8 0 0 1 8-8v4a4 4 0 0 0-4 4H4z"
        />
      </svg>
      <span className="sr-only">{label}</span>
    </span>
  )
}
