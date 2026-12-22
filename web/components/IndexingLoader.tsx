import { Spinner } from '@/components/ui/spinner'

/**
 * Shown while a PDF is being ingested (extract → chunk → embed → store).
 * Indeterminate by design: the backend does not stream per-chunk progress, so
 * we set expectations instead of faking a percentage. Replaces the dropzone
 * while in flight so the user cannot submit a second file.
 */
export function IndexingLoader() {
  return (
    <div
      className="border-border bg-card flex flex-col items-center justify-center gap-3 rounded-xl border p-10 text-center"
      aria-busy="true"
    >
      <Spinner className="text-primary size-8" label="Indexing document" />
      <div className="space-y-1">
        <p className="text-foreground text-sm font-medium">Indexing your document…</p>
        <p className="text-muted-foreground text-xs">
          Extracting text, splitting into passages, and embedding each one. Larger PDFs take longer
          — this can be a minute or so.
        </p>
      </div>
    </div>
  )
}
