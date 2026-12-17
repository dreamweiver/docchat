/**
 * Typed client for the DocChat FastAPI service. The only module that knows the
 * backend's URLs and wire format; UI and hooks depend on these functions, never
 * on `fetch` directly. This keeps transport concerns in one swappable place.
 */

import { SSEParser } from '@/lib/sse'
import type { ChatStreamEvent, IngestResult } from '@/lib/types'

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://127.0.0.1:8000'

/** Upload a PDF to /ingest and return the document id + chunk count. */
export async function ingestPdf(file: File): Promise<IngestResult> {
  const form = new FormData()
  form.append('file', file)

  const res = await fetch(`${API_BASE_URL}/ingest`, { method: 'POST', body: form })
  if (!res.ok) {
    throw new Error(`Ingest failed (${res.status}): ${await safeText(res)}`)
  }
  return (await res.json()) as IngestResult
}

/**
 * Ask a question about a document and yield parsed stream events as they
 * arrive. An async generator so callers can `for await` over tokens without
 * knowing anything about SSE framing.
 */
export async function* streamChat(
  documentId: string,
  question: string,
  signal?: AbortSignal,
): AsyncGenerator<ChatStreamEvent> {
  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document_id: documentId, question }),
    signal,
  })
  if (!res.ok || !res.body) {
    throw new Error(`Chat failed (${res.status}): ${await safeText(res)}`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  const parser = new SSEParser()

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    for (const event of parser.push(decoder.decode(value, { stream: true }))) {
      yield event
    }
  }
}

async function safeText(res: Response): Promise<string> {
  try {
    return await res.text()
  } catch {
    return '<no body>'
  }
}
