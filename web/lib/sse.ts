/**
 * Pure Server-Sent-Events parsing for the /chat stream.
 *
 * Kept free of React and `fetch` so it is trivially unit-testable: feed it
 * raw chunk strings, get typed {@link ChatStreamEvent}s out. The backend emits
 * frames shaped as:
 *
 *   event: citations\n
 *   data: [{...}]\n
 *   \n
 */

import type { AgentStep, ChatStreamEvent, Citation } from '@/lib/types'

/** Parse one complete SSE frame (its lines) into a typed event, or null if unknown. */
export function parseFrame(frame: string): ChatStreamEvent | null {
  let eventName = 'message'
  const dataLines: string[] = []

  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) {
      eventName = line.slice('event:'.length).trim()
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice('data:'.length).trim())
    }
  }

  const data = dataLines.join('\n')

  switch (eventName) {
    case 'step':
      return { type: 'step', step: JSON.parse(data) as AgentStep }
    case 'citations':
      return { type: 'citations', citations: JSON.parse(data) as Citation[] }
    case 'token':
      return { type: 'token', token: JSON.parse(data) as string }
    case 'done':
      return { type: 'done' }
    default:
      return null
  }
}

/**
 * Stateful incremental parser. Call {@link push} with each raw string chunk as
 * it arrives from the network; it returns any complete events decoded so far
 * and buffers the partial remainder for the next call.
 */
export class SSEParser {
  private buffer = ''

  push(chunk: string): ChatStreamEvent[] {
    this.buffer += chunk
    const events: ChatStreamEvent[] = []

    // Frames are separated by a blank line (\n\n).
    let sepIndex: number
    while ((sepIndex = this.buffer.indexOf('\n\n')) !== -1) {
      const frame = this.buffer.slice(0, sepIndex)
      this.buffer = this.buffer.slice(sepIndex + 2)
      const event = parseFrame(frame)
      if (event) events.push(event)
    }

    return events
  }
}
