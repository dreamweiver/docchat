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

/** An agent tool step surfaced live while the answer is being prepared. */
export interface AgentStep {
  tool: string
  summary: string
}

/** A single chat turn rendered in the UI. */
export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  /** Agent progress steps (search/calculate), shown before the answer streams. */
  steps?: AgentStep[]
  /** Epoch ms when this turn was created; rendered as a local time under the bubble. */
  createdAt?: number
}

/**
 * The minimal turn shape sent to the backend as conversation history — role and
 * text only (no id, no citations). The server is stateless: it stores no
 * history, it only reads what each request sends.
 */
export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}

/** Discriminated union of events parsed from the /chat SSE stream. */
export type ChatStreamEvent =
  | { type: 'step'; step: AgentStep }
  | { type: 'citations'; citations: Citation[] }
  | { type: 'token'; token: string }
  | { type: 'done' }
