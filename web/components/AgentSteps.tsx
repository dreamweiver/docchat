'use client'

import type { AgentStep } from '@/lib/types'

interface AgentStepsProps {
  steps: AgentStep[]
}

const ICONS: Record<string, string> = {
  search_document: '🔎',
  calculator: '🧮',
  clarifying_question: '❓',
}

/** Live agent progress — the tools it called (search / calculate) before answering. */
export function AgentSteps({ steps }: AgentStepsProps) {
  if (steps.length === 0) return null
  return (
    <ul className="border-border mb-2 space-y-1 border-l-2 pl-3">
      {steps.map((step, i) => (
        <li key={i} className="text-muted-foreground text-sm sm:text-xs">
          <span aria-hidden className="mr-1">
            {ICONS[step.tool] ?? '⚙️'}
          </span>
          {step.summary}
        </li>
      ))}
    </ul>
  )
}
