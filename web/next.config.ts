import type { NextConfig } from 'next'

const nextConfig: NextConfig = {
  reactCompiler: true,
  env: {
    // Base URL of the FastAPI ai-service. Override in .env.local if needed.
    NEXT_PUBLIC_API_BASE_URL: process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://127.0.0.1:8000',
  },
}

export default nextConfig
