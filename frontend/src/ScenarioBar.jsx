import { useState } from 'react'
import { Play, Pause, RotateCcw } from 'lucide-react'

const ITEMS = [
  ['A', 'Normal'],
  ['B', 'Sensor dies'],
  ['C', 'Noisy sensor'],
  ['D', 'Two fail'],
  ['E', 'Recovery'],
]

export function ScenarioBar({ frame, actions, connected }) {
  const [busy, setBusy] = useState(null)
  const [active, setActive] = useState(null)

  const run = async (id) => {
    setBusy(id)
    setActive(id)
    try { await actions.scenario(id) } finally { setBusy(null) }
  }

  const base = 'shrink-0 rounded-md border px-2.5 py-1 font-medium transition disabled:opacity-40'
  const idle = 'border-[#26354a] bg-[#142033] text-slate-200 hover:border-[#38bdf8]/60'
  const on = 'border-[#38bdf8] bg-[#38bdf8]/20 text-sky-100'

  return (
    <div className="flex items-center gap-2 overflow-x-auto whitespace-nowrap border-b border-[#1c2636] bg-[#0b111a] px-3 py-2 text-xs">
      <span className="shrink-0 text-slate-500">Demo:</span>
      {ITEMS.map(([id, name]) => (
        <button key={id} disabled={!connected || busy !== null} onClick={() => run(id)}
          className={`${base} ${active === id ? on : idle}`} title={`Scenario ${id}`}>
          <b className="mr-1 text-sky-300">{id}</b>{name}
        </button>
      ))}
      <span className="mx-1 h-4 w-px shrink-0 bg-[#26354a]" />
      {frame?.running ? (
        <button className={`${base} ${idle}`} onClick={actions.pause}><Pause size={12} className="mr-1 inline" />Pause</button>
      ) : (
        <button className={`${base} ${idle}`} onClick={actions.start}><Play size={12} className="mr-1 inline" />Play</button>
      )}
      <button className={`${base} ${idle}`} onClick={() => { setActive(null); actions.reset() }}>
        <RotateCcw size={12} className="mr-1 inline" />Reset
      </button>
      {busy && <span className="shrink-0 text-amber-300">Starting scenario {busy}… the first run can take a minute on the free server</span>}
    </div>
  )
}