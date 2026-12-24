import { afterEach, describe, expect, it, vi } from 'vitest'
import { streamChat } from '@/lib/api'
import type { ChatTurn } from '@/lib/types'

/** Build a Response whose body streams one SSE "done" event, so the generator
 * terminates cleanly after we've inspected the request. */
function doneResponse(): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('event: done\ndata: {}\n\n'))
      controller.close()
    },
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

async function drain(gen: AsyncGenerator<unknown>): Promise<void> {
  // Consume the generator to completion so the request is fully issued.
  while (!(await gen.next()).done) {
    // no-op
  }
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('streamChat', () => {
  it('sends document_id, question and history in the request body', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(doneResponse())
    const history: ChatTurn[] = [
      { role: 'user', content: 'about the X API' },
      { role: 'assistant', content: 'it does foo' },
    ]

    await drain(streamChat('doc-1', 'its cost?', history))

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [, init] = fetchMock.mock.calls[0]
    const payload = JSON.parse(String(init?.body))
    expect(payload).toEqual({
      document_id: 'doc-1',
      question: 'its cost?',
      history,
    })
  })

  it('defaults history to an empty array when omitted', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(doneResponse())

    await drain(streamChat('doc-1', 'What?'))

    const [, init] = fetchMock.mock.calls[0]
    const payload = JSON.parse(String(init?.body))
    expect(payload.history).toEqual([])
  })
})
