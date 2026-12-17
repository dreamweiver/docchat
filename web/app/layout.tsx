import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'DocChat — chat with your PDFs',
  description: 'RAG assistant: upload a PDF and ask questions with cited answers.',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
