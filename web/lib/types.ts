/** Shared domain types for the DocChat web client. */

/** Public, non-secret config served by the backend's /config endpoint. */
export interface AppConfig {
  retention_hours: number
}

/** Response from POST /ingest. */
export interface IngestResult {
  document_id: string
  num_chunks: number
}

/** A source citation returned by the /chat stream's `citations` event. */
export interface Citation {
  page_start: number
  page_end: number
  score: number
}

/** A single chat turn rendered in the UI. */
export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
}

/** Discriminated union of events parsed from the /chat SSE stream. */
export type ChatStreamEvent =
  { type: 'citations'; citations: Citation[] } | { type: 'token'; token: string } | { type: 'done' }
