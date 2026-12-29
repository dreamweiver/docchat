'use client'

import { memo } from 'react'
import type { Citation } from '@/lib/types'

interface CitationsProps {
  citations: Citation[]
}

function formatPages(c: Citation): string {
  return c.page_start === c.page_end
    ? `Page ${c.page_start}`
    : `Pages ${c.page_start}–${c.page_end}`
}

/** Renders the source page references for an assistant answer, as dimmed footnotes. */
function CitationsComponent({ citations }: CitationsProps) {
  if (citations.length === 0) return null

  return (
    <div className="mt-2.5 flex flex-wrap items-center gap-1.5" aria-label="Sources">
      <span className="text-muted-foreground text-xs sm:text-[0.7rem]">Sources:</span>
      {citations.map((c, i) => (
        <span
          key={`${c.page_start}-${c.page_end}-${i}`}
          className="border-border bg-muted text-muted-foreground rounded-full border px-2 py-0.5 text-xs font-medium sm:text-[0.7rem]"
          title={`relevance ${c.score.toFixed(3)}`}
        >
          {formatPages(c)}
        </span>
      ))}
    </div>
  )
}

export const Citations = memo(CitationsComponent)
