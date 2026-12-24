/**
 * Typed client for the DocChat FastAPI service. The only module that knows the
 * backend's URLs and wire format; UI and hooks depend on these functions, never
 * on `fetch` directly. This keeps transport concerns in one swappable place.
 */

import { SSEParser } from '@/lib/sse'
import type { AppConfig, ChatStreamEvent, ChatTurn, IngestResult } from '@/lib/types'

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://127.0.0.1:8000'

/** Fetch public, non-secret config (e.g. the retention window to display). */
export async function fetchConfig(): Promise<AppConfig> {
  const res = await fetch(`${API_BASE_URL}/config`)
  if (!res.ok) {
    throw new Error(`Config fetch failed (${res.status})`)
  }
  return (await res.json()) as AppConfig
}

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

/** Delete a document and its chunks (the UI 'Remove' action). */
export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/documents/${documentId}`, { method: 'DELETE' })
  // 404 means it's already gone — treat as success (idempotent delete).
  if (!res.ok && res.status !== 404) {
    throw new Error(`Delete failed (${res.status}): ${await safeText(res)}`)
  }
}

/** Whether a document still exists server-side (validates a restored session). */
export async function documentExists(documentId: string): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE_URL}/documents/${documentId}/exists`)
    if (!res.ok) return false
    const data = (await res.json()) as { exists: boolean }
    return data.exists
  } catch {
    return false
  }
}

/**
 * Ask a question about a document and yield parsed stream events as they
 * arrive. An async generator so callers can `for await` over tokens without
 * knowing anything about SSE framing. `history` carries prior turns so the
 * backend can resolve follow-ups; omit/empty for a stateless single-shot.
 */
export async function* streamChat(
  documentId: string,
  question: string,
  history: ChatTurn[] = [],
  signal?: AbortSignal,
): AsyncGenerator<ChatStreamEvent> {
  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document_id: documentId, question, history }),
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
