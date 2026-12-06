import { ResponsiveContainer, LineChart, Line, XAxis, YAxis } from 'recharts'
import { Play, SkipForward } from 'lucide-react'
import { MODALITIES } from './api'
import { C, Panel, Badge, Waveform, btn, btnPrimary, fmt, pct, cap, statusColor } from './components'

const TAG = {
  observed: ['MEASURED', C.observed, 'Measured by the sensor'],
  reconstructed: ['ESTIMATED', C.recon, 'Estimated from the other sensors, not measured'],
  unavailable: ['NO DATA', C.bad, 'No data and no estimate possible'],
}

function Spark({ history, sensor }) {
  const data = history.slice(-60).map((p) => {
    const s = p.sensors?.[sensor] || {}
    return { t: p.t, observed: s.observed, reconstructed: s.reconstructed }
  })
  if (!data.length) return null
  return (
    <ResponsiveContainer width="100%" height={70}>
      <LineChart data={data} margin={{ top: 4, right: 2, bottom: 0, left: 2 }}>
        <XAxis dataKey="t" hide />
        <YAxis domain={['auto', 'auto']} hide />
        <Line dataKey="observed" stroke={C.observed} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="reconstructed" stroke={C.recon} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

export function Live({ frame, history, actions }) {
  if (!frame) {
    return (
      <Panel title="No data yet">
        <p className="mb-4 text-sm text-slate-400">The simulated machine is paused. Press Play in the demo bar, or start here.</p>
        <div className="flex gap-2">
          <button className={btnPrimary} onClick={actions.start}><Play size={14} /> Start</button>
          <button className={btn} onClick={actions.step}><SkipForward size={14} /> Step</button>
        </div>
      </Panel>
    )
  }
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
      {MODALITIES.map((m) => {
        const s = frame.sensors[m]
        const k = s.trace
        const [tag, tagCol, blurb] = TAG[s.source] || TAG.unavailable
        const value = s.source === 'observed' ? k.observed : k.reconstructed
        return (
          <Panel key={m} title={`${cap(m)} sensor`} right={<Badge color={statusColor(s.status)}>{s.status}</Badge>}>
            <div className="flex items-end justify-between gap-2">
              <div>
                <div className="text-[10px] uppercase tracking-widest text-slate-500">
                  {k.feature}{k.unit === 'deg C' ? ' (°C)' : ''}
                </div>
                <div className="text-3xl font-semibold" style={{ color: tagCol }}>{value == null ? '—' : fmt(value, 3)}</div>
              </div>
              <Badge color={tagCol}>{tag}</Badge>
            </div>
            <div className="mt-1 text-xs" style={{ color: tagCol }}>{blurb}</div>
            {s.source === 'reconstructed' && k.lower != null && (
              <div className="text-xs text-slate-400">Likely between {fmt(k.lower, 3)} and {fmt(k.upper, 3)} (90% interval)</div>
            )}
            {s.injected_fault && <div className="mt-1 text-xs text-amber-300">Injected fault: {s.injected_fault.kind}</div>}

            <div className="mt-2"><Spark history={history} sensor={m} /></div>
            <div className="mt-2 rounded border border-[#1c2636] bg-[#0a0e14] p-2">
              <Waveform wave={s.waveform} color={s.status === 'online' ? C.observed : C.warn} />
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2 text-center text-xs">
              <div><div className="text-slate-500">Trust (reliability)</div><div className="text-base">{pct(s.reliability)}</div></div>
              <div><div className="text-slate-500">Weight in decision</div><div className="text-base">{fmt(s.weight)}</div></div>
            </div>
            {s.reasons?.length > 0 && (
              <ul className="mt-2 list-disc pl-4 text-xs text-slate-400">
                {s.reasons.map((r, i) => <li key={i}>{r}</li>)}
              </ul>
            )}
          </Panel>
        )
      })}
    </div>
  )
}