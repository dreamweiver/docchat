import { describe, expect, it } from 'vitest'
import { SSEParser, parseFrame } from '@/lib/sse'

describe('parseFrame', () => {
  it('parses a citations frame', () => {
    const frame = 'event: citations\ndata: [{"page_start":1,"page_end":2,"score":0.9}]'
    expect(parseFrame(frame)).toEqual({
      type: 'citations',
      citations: [{ page_start: 1, page_end: 2, score: 0.9 }],
    })
  })

  it('parses a token frame', () => {
    const frame = 'event: token\ndata: "hello"'
    expect(parseFrame(frame)).toEqual({ type: 'token', token: 'hello' })
  })

  it('parses a done frame', () => {
    expect(parseFrame('event: done\ndata: {}')).toEqual({ type: 'done' })
  })

  it('parses an agent step frame', () => {
    const frame = 'event: step\ndata: {"tool":"search_document","summary":"Searching: cost"}'
    expect(parseFrame(frame)).toEqual({
      type: 'step',
      step: { tool: 'search_document', summary: 'Searching: cost' },
    })
  })

  it('returns null for an unknown event', () => {
    expect(parseFrame('event: mystery\ndata: {}')).toBeNull()
  })
})

describe('SSEParser (incremental)', () => {
  it('emits complete frames split across chunks', () => {
    const parser = new SSEParser()
    // Frame arrives in two network chunks.
    expect(parser.push('event: token\ndata: "he')).toEqual([])
    const events = parser.push('llo"\n\n')
    expect(events).toEqual([{ type: 'token', token: 'hello' }])
  })

  it('emits multiple frames from one chunk', () => {
    const parser = new SSEParser()
    const chunk =
      'event: token\ndata: "a"\n\n' + 'event: token\ndata: "b"\n\n' + 'event: done\ndata: {}\n\n'
    expect(parser.push(chunk)).toEqual([
      { type: 'token', token: 'a' },
      { type: 'token', token: 'b' },
      { type: 'done' },
    ])
  })

  it('buffers a partial frame until its terminator arrives', () => {
    const parser = new SSEParser()
    expect(parser.push('event: citations\n')).toEqual([])
    expect(parser.push('data: [{"page_start":3,"page_end":3,"score":0.5}]\n\n')).toEqual([
      { type: 'citations', citations: [{ page_start: 3, page_end: 3, score: 0.5 }] },
    ])
  })
})
