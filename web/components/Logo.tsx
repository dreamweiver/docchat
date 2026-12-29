interface LogoProps {
  className?: string
}

/**
 * DocChat mark: a rounded speech bubble with a bottom-left tail and two curved
 * "happy eyes" — a chat that's glad to help. Stroke uses currentColor so the
 * caller sets the color (emerald via text-primary); scales cleanly at any size.
 */
export function Logo({ className }: LogoProps) {
  return (
    <svg
      viewBox="0 0 48 40"
      className={className}
      fill="none"
      stroke="currentColor"
      strokeWidth={3}
      strokeLinecap="round"
      strokeLinejoin="round"
      role="img"
      aria-label="DocChat"
    >
      {/* Speech bubble with a tail at the bottom-left. */}
      <path d="M14 7 H38 a5 5 0 0 1 5 5 V24 a5 5 0 0 1 -5 5 H17 l-6 6 V12 a5 5 0 0 1 5 -5 Z" />
      {/* Two happy eyes: upside-down-U arcs (∩), smiling. */}
      <path d="M18.5 20 a3 3 0 0 1 6 0" />
      <path d="M27.5 20 a3 3 0 0 1 6 0" />
    </svg>
  )
}
