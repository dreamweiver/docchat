'use client'

import { memo } from 'react'
import type { Citation } from '@/lib/types'

interface CitationsProps {
  citations: Citation[]
}

function formatPages(c: Citation): string {
  return c.page_start === c.page_end ? `p. ${c.page_start}` : `p. ${c.page_start}-${c.page_end}`
}

/** Renders the source page references for an assistant answer. */
function CitationsComponent({ citations }: CitationsProps) {
  if (citations.length === 0) return null

  return (
    <div className="mt-2 flex flex-wrap gap-1.5" aria-label="Sources">
      {citations.map((c, i) => (
        <span
          key={`${c.page_start}-${c.page_end}-${i}`}
          className="bg-accent text-accent-foreground rounded-full px-2 py-0.5 text-xs font-medium"
          title={`relevance ${c.score.toFixed(3)}`}
        >
          {formatPages(c)}
        </span>
      ))}
    </div>
  )
}

export const Citations = memo(CitationsComponent)
