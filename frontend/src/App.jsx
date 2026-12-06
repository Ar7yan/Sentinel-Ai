import { useEffect, useRef, useState } from 'react'
import {
  Compass, LayoutDashboard, Activity, Cpu, FlaskConical, Target, ScrollText, Settings, Bell, Wifi, WifiOff,
} from 'lucide-react'
import { API, useSentinel } from './api'
import { Badge, C, condColor } from './components'
import { Intelligence, Lab, Analytics, Logs, SettingsPage } from './pages'
import { Live } from './SensorsLive'
import { WakeScreen } from './WakeScreen'
import { Overview } from './OverviewPage'
import { ScenarioBar } from './ScenarioBar'
import { Guide } from './Guide'

const NAV = [
  ['guide', 'Start Here', Compass, 'Start here',
    'What this app does, how to read it, and one-click demo stories.'],
  ['overview', 'Machine Status', LayoutDashboard, 'Machine status',
    'One-glance summary: is the machine healthy, and how many sensors can we still trust?'],
  ['live', 'Sensors Live', Activity, 'Sensors live',
    'Each sensor\'s live signal, whether it is working, and whether the value shown is measured or estimated.'],
  ['intelligence', 'Why It Decided', Cpu, 'Why it decided',
    'The reasoning: which sensors are trusted, what was estimated, and how sure the system is. More technical.'],
  ['lab', 'Experiment Lab', FlaskConical, 'Experiment lab',
    'Break sensors, add noise, and compare estimated values against the hidden truth.'],
  ['analytics', 'Proof & Results', Target, 'Proof and results',
    'Measured accuracy on machines the models never saw, compared against simple alternatives.'],
  ['logs', 'Event Log', ScrollText, 'Event log',
    'A timeline of everything that happened: failures, recoveries and condition changes.'],
  ['settings', 'About & Limits', Settings, 'About and limits',
    'Connection details and the honest list of what this system cannot do.'],
]

export default function App() {
  const [page, setPage] = useState('guide')
  const [seenAlerts, setSeenAlerts] = useState(0)
  const s = useSentinel()
  const { frame, history, events, controls, evaluation, actions, connected, error, lastUpdate } = s

    const [ever, setEver] = useState(false)
    useEffect(() => { if (connected) setEver(true) }, [connected])

  // On a fresh, idle server start Scenario A once, so the dashboard is alive on first load.
  const autoRef = useRef(false)
  useEffect(() => {
    if (connected && controls && !frame && !controls.running && !autoRef.current) {
      autoRef.current = true
      actions.scenario('A')
    }
  }, [connected, controls, frame]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!ever && !connected) return <WakeScreen />

  const alerts = events.filter((e) => e.level !== 'info').length
  const unseen = Math.max(0, alerts - seenAlerts)
  const cond = frame?.health?.condition
  const statusText = !connected ? 'BACKEND OFFLINE' : cond ? `MACHINE ${cond.toUpperCase()}` : 'STANDBY'
  const statusCol = !connected ? C.bad : condColor(cond)
  const current = NAV.find((n) => n[0] === page)

  return (
    <div className="flex h-full">
      <aside className="flex w-14 shrink-0 flex-col border-r border-[#1c2636] bg-[#0b111a] md:w-56">
        <div className="border-b border-[#1c2636] px-2 py-4 md:px-4">
          <div className="hidden text-lg font-semibold tracking-[0.2em] text-sky-300 md:block">SENTINEL AI</div>
          <div className="hidden text-[10px] leading-tight text-slate-500 md:mt-1 md:block">When sensors fail,<br />intelligence doesn't.</div>
          <div className="text-center text-sm font-bold text-sky-300 md:hidden">S</div>
        </div>
        <nav className="flex-1 space-y-0.5 p-1.5 md:p-2">
          {NAV.map(([id, label, Icon]) => (
            <button key={id} onClick={() => setPage(id)} title={label}
              className={`flex w-full items-center justify-center gap-2.5 rounded-md px-2 py-2 text-sm transition md:justify-start md:px-3 ${
                page === id ? 'bg-[#38bdf8]/15 text-sky-200' : 'text-slate-400 hover:bg-[#142033] hover:text-slate-200'}`}>
              <Icon size={16} /> <span className="hidden md:inline">{label}</span>
            </button>
          ))}
        </nav>
        <div className="hidden border-t border-[#1c2636] p-3 text-[10px] text-slate-600 md:block">SenseFusion · SNH-AI-04</div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-2 border-b border-[#1c2636] bg-[#0b111a] px-3 py-2.5 sm:gap-3 sm:px-4">
          <Badge color={statusCol}>{statusText}</Badge>
          <span className="hidden text-xs text-slate-400 sm:inline">Machine <b className="text-slate-200">MTR-014</b> (simulated)</span>
          <Badge color={C.recon}>Simulation</Badge>
          <Badge color={frame?.running ? C.ok : C.muted}>{frame?.running ? 'live' : 'paused'}</Badge>
          <span className="ml-auto flex items-center gap-3 text-xs text-slate-500 sm:gap-4">
            <span className="flex items-center gap-1">
              {connected ? <Wifi size={14} color={C.ok} /> : <WifiOff size={14} color={C.bad} />}
              <span className="hidden sm:inline">Last update {lastUpdate ? lastUpdate.toLocaleTimeString() : '—'}</span>
            </span>
            <button className="relative" title="Alerts" onClick={() => { setSeenAlerts(alerts); setPage('logs') }}>
              <Bell size={17} />
              {unseen > 0 && (
                <span className="absolute -right-2 -top-2 rounded-full bg-red-500 px-1 text-[9px] font-bold text-white">{unseen > 99 ? '99+' : unseen}</span>
              )}
            </button>
          </span>
        </header>

        <div className="border-b border-amber-500/20 bg-amber-500/10 px-3 py-1 text-center text-[11px] text-amber-200">
          All sensor data is SIMULATED. Reconstructed values are estimates, never measurements.
        </div>

        <ScenarioBar frame={frame} actions={actions} connected={connected} />

        {error && (
          <div className="flex items-center justify-between gap-3 border-b border-red-500/30 bg-red-500/10 px-4 py-1.5 text-xs text-red-200">
            <span>{String(error)}</span>
            <button onClick={() => s.setError(null)}>dismiss</button>
          </div>
        )}
        {!connected && (
          <div className="border-b border-red-500/30 bg-red-500/10 px-4 py-1.5 text-xs text-red-200">
            Cannot reach the backend at {API}. If it is the free hosted server it may be waking up (about a minute); otherwise start it with: python -m uvicorn backend.app.main:app --port 8000
          </div>
        )}

        <main className="flex-1 overflow-auto p-3 sm:p-4">
          <div className="mb-4">
            <h1 className="text-lg font-semibold text-slate-100">{current[3]}</h1>
            <p className="text-sm text-slate-500">{current[4]}</p>
          </div>
          {page === 'guide' && <Guide frame={frame} evaluation={evaluation} actions={actions} go={setPage} />}
          {page === 'overview' && <Overview frame={frame} history={history} events={events} actions={actions} />}
          {page === 'live' && <Live frame={frame} history={history} actions={actions} />}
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