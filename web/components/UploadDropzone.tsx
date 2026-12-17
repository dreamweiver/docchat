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
        dragOver ? 'border-emerald-500 bg-emerald-50' : 'border-gray-300 bg-white'
      } ${disabled ? 'cursor-not-allowed opacity-50' : 'hover:border-emerald-400'}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      <p className="text-sm font-medium text-gray-700">Drop a PDF here, or click to choose</p>
      <p className="mt-1 text-xs text-gray-400">Text-based PDFs only</p>
    </div>
  )
}
