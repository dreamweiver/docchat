'use client'

import { useCallback, useRef, useState } from 'react'

interface UploadDropzoneProps {
  onFile: (file: File) => void
  disabled?: boolean
}

/** Drag-and-drop + click-to-pick PDF selector. Presentational; delegates work via onFile. */
export function UploadDropzone({ onFile, disabled = false }: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragOver, setDragOver] = useState(false)

  const handleFiles = useCallback(
    (files: FileList | null) => {
      const file = files?.[0]
      if (file && file.type === 'application/pdf') onFile(file)
    },
    [onFile],
  )

  return (
    <div
      role="button"
      tabIndex={0}
      aria-disabled={disabled}
      aria-label="Upload a PDF: drop a file here or activate to choose one"
      onClick={() => !disabled && inputRef.current?.click()}
      onKeyDown={(e) => {
        if (!disabled && (e.key === 'Enter' || e.key === ' ')) inputRef.current?.click()
      }}
      onDragOver={(e) => {
        e.preventDefault()
        if (!disabled) setDragOver(true)
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragOver(false)
        if (!disabled) handleFiles(e.dataTransfer.files)
      }}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-10 text-center transition ${
        dragOver ? 'border-primary bg-accent' : 'border-border bg-card'
      } ${disabled ? 'cursor-not-allowed opacity-50' : 'hover:border-primary/60'}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      <p className="text-foreground text-sm font-medium">Drop a PDF here, or click to choose</p>
      <p className="text-muted-foreground mt-1 text-xs">Text-based PDFs only</p>
    </div>
  )
}
