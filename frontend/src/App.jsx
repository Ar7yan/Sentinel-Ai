import { useState } from 'react'
import {
  LayoutDashboard, Activity, Cpu, FlaskConical, Target, ScrollText, Settings, Bell, Wifi, WifiOff,
} from 'lucide-react'
import { API, useSentinel } from './api'
import { Badge, C, condColor } from './components'
import { Overview, Live, Intelligence, Lab, Analytics, Logs, SettingsPage } from './pages'

const NAV = [
  ['overview', 'Overview', LayoutDashboard],
  ['live', 'Live Monitoring', Activity],
  ['intelligence', 'Sensor Intelligence', Cpu],
  ['lab', 'Reconstruction Lab', FlaskConical],
  ['analytics', 'Analytics', Target],
  ['logs', 'System Logs', ScrollText],
  ['settings', 'Settings', Settings],
]

export default function App() {
  const [page, setPage] = useState('overview')
  const [seenAlerts, setSeenAlerts] = useState(0)
  const s = useSentinel()
  const { frame, history, events, controls, evaluation, actions, connected, error, lastUpdate } = s

  const alerts = events.filter((e) => e.level !== 'info').length
  const unseen = Math.max(0, alerts - seenAlerts)
  const cond = frame?.health?.condition
  const statusText = !connected ? 'BACKEND OFFLINE' : cond ? `MACHINE ${cond.toUpperCase()}` : 'STANDBY'
  const statusCol = !connected ? C.bad : condColor(cond)

  return (
    <div className="flex h-full">
      <aside className="hidden w-56 shrink-0 flex-col border-r border-[#1c2636] bg-[#0b111a] md:flex">
        <div className="border-b border-[#1c2636] px-4 py-4">
          <div className="text-lg font-semibold tracking-[0.2em] text-sky-300">SENTINEL AI</div>
          <div className="mt-1 text-[10px] leading-tight text-slate-500">When sensors fail,<br />intelligence doesn't.</div>
        </div>
        <nav className="flex-1 space-y-0.5 p-2">
          {NAV.map(([id, label, Icon]) => (
            <button key={id} onClick={() => setPage(id)}
              className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-sm transition ${
                page === id ? 'bg-[#38bdf8]/15 text-sky-200' : 'text-slate-400 hover:bg-[#142033] hover:text-slate-200'}`}>
              <Icon size={16} /> {label}
            </button>
          ))}
        </nav>
        <div className="border-t border-[#1c2636] p-3 text-[10px] text-slate-600">SenseFusion · SNH-AI-04</div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-[#1c2636] bg-[#0b111a] px-4 py-2.5">
          <Badge color={statusCol}>{statusText}</Badge>
          <span className="text-xs text-slate-400">Machine <b className="text-slate-200">MTR-014</b> (simulated)</span>
          <Badge color={C.recon}>Simulation mode</Badge>
          <Badge color={frame?.running ? C.ok : C.muted}>{frame?.running ? 'live' : 'paused'}</Badge>
          <span className="ml-auto flex items-center gap-4 text-xs text-slate-500">
            <span className="flex items-center gap-1">
              {connected ? <Wifi size={14} color={C.ok} /> : <WifiOff size={14} color={C.bad} />}
              Last update {lastUpdate ? lastUpdate.toLocaleTimeString() : '—'}
            </span>
            <button className="relative" title="Alerts" onClick={() => { setSeenAlerts(alerts); setPage('logs') }}>
              <Bell size={17} />
              {unseen > 0 && (
                <span className="absolute -right-2 -top-2 rounded-full bg-red-500 px-1 text-[9px] font-bold text-white">{unseen > 99 ? '99+' : unseen}</span>
              )}
            </button>
          </span>
        </header>

        <div className="border-b border-amber-500/20 bg-amber-500/10 px-4 py-1 text-center text-[11px] text-amber-200">
          All sensor data is SIMULATED. Reconstructed values are estimates, never measurements.
        </div>

        {error && (
          <div className="flex items-center justify-between border-b border-red-500/30 bg-red-500/10 px-4 py-1.5 text-xs text-red-200">
            <span>{String(error)}</span>
            <button onClick={() => s.setError(null)}>dismiss</button>
          </div>
        )}
        {!connected && (
          <div className="border-b border-red-500/30 bg-red-500/10 px-4 py-1.5 text-xs text-red-200">
            Cannot reach the backend at {API}. Start it with: python -m uvicorn backend.app.main:app --port 8000
          </div>
        )}

        <main className="flex-1 overflow-auto p-4">
          {page === 'overview' && <Overview frame={frame} history={history} actions={actions} />}
          {page === 'live' && <Live frame={frame} actions={actions} />}
          {page === 'intelligence' && <Intelligence frame={frame} actions={actions} />}
          {page === 'lab' && <Lab frame={frame} history={history} controls={controls} actions={actions} />}
          {page === 'analytics' && <Analytics evaluation={evaluation} frame={frame} />}
          {page === 'logs' && <Logs events={events} />}
          {page === 'settings' && <SettingsPage api={API} connected={connected} controls={controls} actions={actions} />}
        </main>
      </div>
    </div>
  )
}