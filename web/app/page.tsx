'use client'

import { UploadDropzone } from '@/components/UploadDropzone'
import { ChatPanel } from '@/components/ChatPanel'
import { useIngest } from '@/hooks/useIngest'

/**
 * Home page: compose upload → chat. All state lives in hooks and all transport
 * in lib/api; this file only wires presentational pieces together.
 */
export default function Home() {
  const { status, result, error, ingest, reset } = useIngest()

  return (
    <main className="mx-auto flex min-h-screen max-w-3xl flex-col gap-6 p-6">
      <header>
        <h1 className="text-2xl font-bold text-gray-900">DocChat</h1>
        <p className="text-sm text-gray-500">Upload a PDF and ask questions — answers cite the source pages.</p>
      </header>

      {status !== 'ready' ? (
        <section className="space-y-3">
          <UploadDropzone onFile={ingest} disabled={status === 'uploading'} />
          {status === 'uploading' ? (
            <p className="text-sm text-gray-500">Indexing document…</p>
          ) : null}
          {status === 'error' ? <p className="text-sm text-red-600">{error}</p> : null}
        </section>
      ) : (
        <section className="flex flex-1 flex-col overflow-hidden rounded-xl border border-gray-200">
          <div className="flex items-center justify-between border-b border-gray-200 bg-gray-50 px-4 py-2">
            <span className="text-sm text-gray-600">
              Indexed {result?.num_chunks} chunks · ready to chat
            </span>
            <button
              type="button"
              onClick={reset}
              className="text-sm font-medium text-emerald-700 hover:underline"
            >
              New document
            </button>
          </div>
          {result ? <ChatPanel documentId={result.document_id} /> : null}
        </section>
      )}
    </main>
  )
}
