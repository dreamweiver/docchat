'use client'

import { useState } from 'react'
import { Menu } from 'lucide-react'
import { UploadDropzone } from '@/components/UploadDropzone'
import { IndexingLoader } from '@/components/IndexingLoader'
import { ChatPanel } from '@/components/ChatPanel'
import { RetentionNotice } from '@/components/RetentionNotice'
import { ConfirmDialog } from '@/components/ConfirmDialog'
import { Logo } from '@/components/Logo'
import { Button } from '@/components/ui/button'
import { Sheet, SheetClose, SheetContent, SheetTitle, SheetTrigger } from '@/components/ui/sheet'
import { useSession } from '@/hooks/useSession'
import { useConfig } from '@/hooks/useConfig'

const REPO_URL = 'https://github.com/dreamweiver/docchat'

/**
 * Home page: compose upload → chat. Session state (document + messages) lives in
 * useSession, which also persists/restores it; this file only wires UI together.
 */
export default function Home() {
  const { status, documentId, numChunks, messages, setMessages, error, ingest, clear } =
    useSession()
  const config = useConfig()
  const [confirmClear, setConfirmClear] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)

  const handleClear = () => {
    setConfirmClear(false)
    void clear()
  }

  const requestClear = () => {
    setMenuOpen(false)
    setConfirmClear(true)
  }

  const requestNew = () => {
    setMenuOpen(false)
    void clear()
  }

  return (
    <main className="mx-auto flex h-[100svh] w-full max-w-3xl flex-col gap-3 overflow-hidden p-3 sm:gap-4 sm:p-6">
      <header className="flex shrink-0 items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2.5">
          <Logo className="text-primary size-8 shrink-0 sm:size-9" />
          <div className="min-w-0">
            <h1 className="text-foreground text-xl font-bold sm:text-2xl">DocChat</h1>
            <p className="text-muted-foreground hidden text-sm sm:block">
              Upload a PDF and ask questions — answers cite the source pages.
            </p>
          </div>
        </div>

        {status === 'ready' ? (
          <>
            {/* Desktop/tablet: inline actions. */}
            <div className="hidden items-center gap-2 sm:flex">
              <Button variant="destructive" size="sm" onClick={() => setConfirmClear(true)}>
                Clear document
              </Button>
              <Button variant="outline" size="sm" onClick={() => void clear()}>
                New document
              </Button>
            </div>

            {/* Mobile: actions in a right-side drawer. */}
            <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
              <SheetTrigger
                render={
                  <Button variant="outline" size="icon" className="sm:hidden" aria-label="Menu">
                    <Menu className="size-4" />
                  </Button>
                }
              />
              <SheetContent>
                <SheetTitle>Document</SheetTitle>
                <div className="mt-4 flex flex-col gap-2">
                  <Button variant="destructive" onClick={requestClear}>
                    Clear document
                  </Button>
                  <Button variant="outline" onClick={requestNew}>
                    New document
                  </Button>
                  <SheetClose render={<Button variant="ghost" className="mt-2" />}>
                    Close
                  </SheetClose>
                </div>
              </SheetContent>
            </Sheet>
          </>
        ) : null}
      </header>

      {status === 'restoring' ? (
        <p className="text-muted-foreground text-sm">Restoring your session…</p>
      ) : status !== 'ready' ? (
        <section className="space-y-3 overflow-y-auto">
          {status === 'uploading' ? <IndexingLoader /> : <UploadDropzone onFile={ingest} />}
          {status === 'error' ? <p className="text-destructive text-sm">{error}</p> : null}
          <RetentionNotice retentionHours={config?.retention_hours ?? null} />
        </section>
      ) : (
        <section className="flex min-h-0 flex-1 flex-col gap-2">
          <div className="border-border flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border">
            <div className="border-border bg-muted/50 text-muted-foreground shrink-0 truncate border-b px-3 py-1.5 text-xs sm:px-4">
              Indexed {numChunks} chunks · ready to chat
            </div>
            {documentId ? (
              <ChatPanel documentId={documentId} messages={messages} setMessages={setMessages} />
            ) : null}
          </div>
          <RetentionNotice retentionHours={config?.retention_hours ?? null} />
        </section>
      )}

      <footer className="text-muted-foreground shrink-0 pt-0.5 text-center text-[0.65rem] sm:pt-1 sm:text-xs">
        Built by{' '}
        <a
          href={REPO_URL}
          target="_blank"
          rel="noopener noreferrer"
          aria-label="dreamweiver on GitHub (opens in a new tab)"
          className="text-primary font-medium underline underline-offset-2"
        >
          dreamweiver
        </a>
      </footer>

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
