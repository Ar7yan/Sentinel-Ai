import { useEffect, useRef, useState } from 'react'
import {
  Compass, LayoutDashboard, Activity, Cpu, FlaskConical, Target, ScrollText, Settings, Bell, Wifi, WifiOff, Upload,
} from 'lucide-react'
import { API, useSentinel } from './api'
import { Badge, C, condColor } from './components'
import { Intelligence, Lab, Analytics, Logs, SettingsPage } from './pages'
import { Live } from './SensorsLive'
import { WakeScreen } from './WakeScreen'
import { Overview } from './OverviewPage'
import { ScenarioBar } from './ScenarioBar'
import { Guide } from './Guide'
import { TryYourData } from './TryYourData'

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
  ['try', 'Try Your Data', Upload, 'Try your own data',
    'Upload a CSV of sensor readings and watch SENTINEL detect failures, reconstruct missing sensors and judge the machine.'],
  ['analytics', 'Proof & Results', Target, 'Proof and results',
    'Measured accuracy on machines the models never saw, compared against simple alternatives.'],
  ['logs', 'Event Log', ScrollText, 'Event log',
    'A timeline of everything that happened: failures, recoveries and condition changes.'],
  ['settings', 'About & Limits', Settings, 'About and limits',
    'Connection details and the honest list of what this system cannot do.'],
]

function LogoMark({ size = 32 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <circle cx="20" cy="20" r="17" stroke="#a78bfa" strokeOpacity="0.4" strokeWidth="1.5" />
      <circle cx="20" cy="20" r="11" stroke="#a78bfa" strokeOpacity="0.65" strokeWidth="1.5" strokeDasharray="3 4" />
      <g className="radar-sweep">
        <path d="M20 20 L20 3 A17 17 0 0 1 35 11 Z" fill="url(#sg)" />
      </g>
      <circle cx="20" cy="20" r="3.2" fill="#c4b5fd" />
      <circle cx="29" cy="13" r="2" fill="#f59e0b" />
      <defs>
        <linearGradient id="sg" x1="20" y1="20" x2="35" y2="6" gradientUnits="userSpaceOnUse">
          <stop stopColor="#a78bfa" stopOpacity="0" />
          <stop offset="1" stopColor="#e879f9" stopOpacity="0.6" />
        </linearGradient>
      </defs>
    </svg>
  )
}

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
    <div className="flex h-full flex-col">
      {/* ---------- top navbar ---------- */}
      <header className="border-b border-[#1c2636] bg-[#0b111a]">
        <div className="flex items-center gap-3 px-3 py-2 sm:gap-5 sm:px-5">
          <button onClick={() => setPage('guide')} className="flex shrink-0 items-center gap-2.5" title="SENTINEL AI">
            <LogoMark />
            <div className="hidden text-left sm:block">
              <div className="font-display gradient-text text-[16px] font-bold leading-none tracking-[0.18em]">SENTINEL AI</div>
              <div className="mt-1 text-[9px] leading-none text-slate-500">When sensors fail, intelligence doesn't.</div>
            </div>
          </button>

          <nav className="nav-scroll flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
            {NAV.map(([id, label, Icon]) => (
              <button key={id} onClick={() => setPage(id)} title={label}
                className={`relative flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-sm transition ${
                  page === id ? 'bg-gradient-to-b from-violet-400/20 to-fuchsia-500/10 text-violet-100' : 'text-slate-400 hover:bg-white/5 hover:text-slate-100'}`}>
                <Icon size={15} className={page === id ? 'text-violet-300' : ''} />
                <span className="hidden lg:inline">{label}</span>
                {page === id && <span className="absolute inset-x-3 -bottom-[9px] h-0.5 rounded-full bg-gradient-to-r from-violet-400 to-fuchsia-400 shadow-[0_0_10px_#a78bfa]" />}
              </button>
            ))}
          </nav>

          <div className="flex shrink-0 items-center gap-3 text-xs text-slate-500">
            <span className="flex items-center gap-1.5" title={connected ? 'Connected' : 'Offline'}>
              {connected ? <Wifi size={14} color={C.ok} /> : <WifiOff size={14} color={C.bad} />}
              <span className="hidden xl:inline">Last update {lastUpdate ? lastUpdate.toLocaleTimeString() : '—'}</span>
            </span>
            <button className="relative rounded-lg p-1.5 transition hover:bg-white/5 hover:text-slate-200" title="Alerts"
              onClick={() => { setSeenAlerts(alerts); setPage('logs') }}>
              <Bell size={17} />
              {unseen > 0 && (
                <span className="absolute -right-1 -top-1 rounded-full bg-red-500 px-1 text-[9px] font-bold text-white">{unseen > 99 ? '99+' : unseen}</span>
              )}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 border-t border-[#1c2636] px-3 py-1.5 sm:gap-3 sm:px-5">
          <Badge color={statusCol} pulse={connected}>{statusText}</Badge>
          <span className="hidden text-xs text-slate-400 sm:inline">Machine <b className="text-slate-200">MTR-014</b> (simulated)</span>
          <Badge color={C.recon}>Simulation</Badge>
          <Badge color={frame?.running ? C.ok : C.muted} pulse={!!frame?.running}>{frame?.running ? 'live' : 'paused'}</Badge>
        </div>
      </header>

      <div className="border-b border-amber-500/20 bg-gradient-to-r from-amber-500/5 via-amber-500/15 to-amber-500/5 px-3 py-1 text-center text-[11px] text-amber-200">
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

      {/* ---------- page + footer ---------- */}
      <main className="min-h-0 flex-1 overflow-auto">
        <div className="mx-auto max-w-[1400px] p-3 sm:p-6">
          <div className="mb-5">
            <h1 className="font-display gradient-text text-2xl font-bold tracking-tight sm:text-3xl">{current[3]}</h1>
            <p className="mt-1 max-w-3xl text-sm text-slate-400">{current[4]}</p>
          </div>
          <div key={page} className="page-enter space-y-4">
            {page === 'guide' && <Guide frame={frame} evaluation={evaluation} actions={actions} go={setPage} />}
            {page === 'overview' && <Overview frame={frame} history={history} events={events} actions={actions} />}
            {page === 'live' && <Live frame={frame} history={history} actions={actions} />}
            {page === 'intelligence' && <Intelligence frame={frame} actions={actions} />}
            {page === 'lab' && <Lab frame={frame} history={history} controls={controls} actions={actions} />}
            {page === 'try' && <TryYourData />}
            {page === 'analytics' && <Analytics evaluation={evaluation} frame={frame} />}
            {page === 'logs' && <Logs events={events} />}
            {page === 'settings' && <SettingsPage api={API} connected={connected} controls={controls} actions={actions} />}
          </div>
        </div>

        <footer className="mt-8 border-t border-[#1c2636] bg-[#0b111a]">
          <div className="mx-auto flex max-w-[1400px] flex-col gap-3 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6">
            <div className="flex items-center gap-2.5">
              <LogoMark size={22} />
              <span><b className="font-display tracking-widest text-slate-300">SENTINEL AI</b> · Missing-sensor intelligence</span>
            </div>
            <div className="text-slate-500">SenseFusion · SNH-AI-04 · All data on this site is <span className="text-amber-300">SIMULATED</span> unless marked as real-data validation</div>
            <div className="flex items-center gap-4">
              <a className="transition hover:text-violet-300" href="https://github.com/Ar7yan/Sentinel-Ai" target="_blank" rel="noreferrer">GitHub</a>
              <button className="transition hover:text-violet-300" onClick={() => setPage('analytics')}>Proof &amp; Results</button>
              <button className="transition hover:text-violet-300" onClick={() => setPage('settings')}>About &amp; Limits</button>
            </div>
          </div>
        </footer>
      </main>
    </div>
  )
}