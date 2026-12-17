'use client'

import { useState } from 'react'
import { UploadDropzone } from '@/components/UploadDropzone'
import { ChatPanel } from '@/components/ChatPanel'
import { RetentionNotice } from '@/components/RetentionNotice'
import { ConfirmDialog } from '@/components/ConfirmDialog'
import { Button } from '@/components/ui/button'
import { useSession } from '@/hooks/useSession'
import { useConfig } from '@/hooks/useConfig'

/**
 * Home page: compose upload → chat. Session state (document + messages) lives in
 * useSession, which also persists/restores it; this file only wires UI together.
 */
export default function Home() {
  const { status, documentId, numChunks, messages, setMessages, error, ingest, clear } =
    useSession()
  const config = useConfig()
  const [confirmClear, setConfirmClear] = useState(false)

  const handleClear = () => {
    setConfirmClear(false)
    void clear()
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-3xl flex-col gap-6 p-6">
      <header>
        <h1 className="text-foreground text-2xl font-bold">DocChat</h1>
        <p className="text-muted-foreground text-sm">
          Upload a PDF and ask questions — answers cite the source pages.
        </p>
      </header>

      {status === 'restoring' ? (
        <p className="text-muted-foreground text-sm">Restoring your session…</p>
      ) : status !== 'ready' ? (
        <section className="space-y-3">
          <UploadDropzone onFile={ingest} disabled={status === 'uploading'} />
          {status === 'uploading' ? (
            <p className="text-muted-foreground text-sm">Indexing document…</p>
          ) : null}
          {status === 'error' ? <p className="text-destructive text-sm">{error}</p> : null}
          <RetentionNotice retentionHours={config?.retention_hours ?? null} />
        </section>
      ) : (
        <section className="flex flex-1 flex-col gap-2">
          <div className="border-border flex flex-1 flex-col overflow-hidden rounded-xl border">
            <div className="border-border bg-muted/50 flex items-center justify-between border-b px-4 py-2">
              <span className="text-muted-foreground text-sm">
                Indexed {numChunks} chunks · ready to chat
              </span>
              <div className="flex items-center gap-2">
                <Button variant="destructive" size="sm" onClick={() => setConfirmClear(true)}>
                  Clear document
                </Button>
                <Button variant="outline" size="sm" onClick={() => void clear()}>
                  New document
                </Button>
              </div>
            </div>
            {documentId ? (
              <ChatPanel documentId={documentId} messages={messages} setMessages={setMessages} />
            ) : null}
          </div>
          <RetentionNotice retentionHours={config?.retention_hours ?? null} />
        </section>
      )}

      <ConfirmDialog
        open={confirmClear}
        title="Clear this document?"
        message="This permanently removes the document and its data from the server. You'll need to upload again to ask more questions."
        confirmLabel="Clear document"
        destructive
        onConfirm={handleClear}
        onCancel={() => setConfirmClear(false)}
      />
    </main>
  )
}
