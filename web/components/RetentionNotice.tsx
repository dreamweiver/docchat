'use client'

interface RetentionNoticeProps {
  retentionHours: number | null
}

/** Small, always-visible notice telling the user their document auto-expires. */
export function RetentionNotice({ retentionHours }: RetentionNoticeProps) {
  const text =
    retentionHours != null
      ? `Uploaded documents are automatically deleted ${retentionHours} hours after upload.`
      : 'Uploaded documents are automatically deleted after a set period.'

  return (
    <p className="text-muted-foreground flex items-center gap-1.5 text-xs" role="note">
      <span aria-hidden>🔒</span>
      {text} Use “New document” to remove yours sooner.
    </p>
  )
}
