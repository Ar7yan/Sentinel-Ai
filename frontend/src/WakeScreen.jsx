import { useEffect, useState } from 'react'
import { API, http } from './api'

export function WakeScreen() {
  const [sec, setSec] = useState(0)
  const local = API.includes('127.0.0.1') || API.includes('localhost')

  useEffect(() => {
    const id = setInterval(() => setSec((s) => s + 1), 1000)
    http.get('/api/status').catch(() => {}) // also nudges a sleeping host awake
    return () => clearInterval(id)
  }, [])

  return (
    <div className="flex h-full items-center justify-center p-6">
      <div className="w-full max-w-md rounded-xl border border-[#1c2636] bg-[#0f1520] p-6 text-center">
        <div className="text-xl font-semibold tracking-[0.2em] text-sky-300">SENTINEL AI</div>
        <div className="mx-auto my-5 h-10 w-10 animate-spin rounded-full border-4 border-[#1c2636] border-t-sky-400" />
        <div className="text-lg font-medium text-slate-100">
          {local ? 'Waiting for the backend…' : 'Waking up the server…'}
        </div>
        <div className="mt-1 text-sm text-slate-400">{sec}s</div>
        <div className="mx-auto mt-3 h-1.5 w-full rounded bg-[#1c2636]">
          <div className="h-1.5 rounded bg-sky-400 transition-all" style={{ width: `${Math.min(sec / 60, 1) * 100}%` }} />
        </div>
        <p className="mt-4 text-xs leading-relaxed text-slate-500">
          {local
            ? 'Start the backend in a terminal: python -m uvicorn backend.app.main:app --port 8000. This page connects automatically.'
            : 'The free hosted server sleeps when idle and normally wakes within about a minute. This page connects automatically, so there is nothing to click.'}
        </p>
        <p className="mt-3 text-[11px] text-amber-300">All data in this app is SIMULATED.</p>
      </div>
    </div>
  )
}