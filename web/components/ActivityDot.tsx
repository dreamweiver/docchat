'use client'

interface ActivityDotProps {
  /** Animate the dots while the agent is working. */
  active: boolean
}

/**
 * The app's "working" signal beside the in-flight answer: three emerald dots
 * that bounce in sequence (the familiar chat typing convention). Under
 * prefers-reduced-motion the bounce is suppressed and the dots sit solid so the
 * signal still reads without motion.
 */
export function ActivityDot({ active }: ActivityDotProps) {
  if (!active) return null
  const dot = 'bg-primary size-1.5 rounded-full'
  return (
    <span
      className="inline-flex items-center gap-1"
      role="status"
      aria-label="Assistant is working"
    >
      <span className={`${dot} motion-safe:[animation:dot-bounce_1.2s_0ms_infinite_ease-in-out]`} />
      <span
        className={`${dot} motion-safe:[animation:dot-bounce_1.2s_200ms_infinite_ease-in-out]`}
      />
      <span
        className={`${dot} motion-safe:[animation:dot-bounce_1.2s_400ms_infinite_ease-in-out]`}
      />
    </span>
  )
}
