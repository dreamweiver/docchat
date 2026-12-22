import { Spinner } from '@/components/ui/spinner'

/**
 * Shown in the assistant bubble while DocChat is preparing an answer — i.e.
 * after the question is sent but before the first token streams back (the
 * retrieve → build-prompt → first-token gap). Replaced by streamed text as
 * soon as content arrives.
 */
export function TypingIndicator() {
  return (
    <span className="text-muted-foreground inline-flex items-center gap-2" aria-live="polite">
      <Spinner className="size-3.5" label="Preparing answer" />
      <span className="text-sm">Preparing answer…</span>
    </span>
  )
}
