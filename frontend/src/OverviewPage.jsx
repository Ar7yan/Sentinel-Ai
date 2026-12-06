import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from 'recharts'
import { Play, SkipForward } from 'lucide-react'
import { MODALITIES } from './api'
import {
  C, Panel, Badge, Gauge, btn, btnPrimary, pct, cap, condColor, statusColor, chartTip, chartTick,
} from './components'

const COND_TEXT = {
  normal: 'The machine looks healthy.',
  warning: 'The machine is showing signs of wear. Plan an inspection soon.',
  critical: 'The machine is in poor condition. Inspect it promptly.',
}
const TAG = {
  observed: ['MEASURED', C.observed],
  reconstructed: ['ESTIMATED', C.recon],
  unavailable: ['NO DATA', C.bad],
}

function plainStatus(frame) {
  const S = frame.sensors
  const h = frame.health || {}
  const bad = MODALITIES.filter((m) => S[m].status !== 'online')
  const est = MODALITIES.filter((m) => S[m].source === 'reconstructed')
  const parts = [h.available ? COND_TEXT[h.condition] : 'The system cannot judge the machine: no sensor is giving usable data.']
  if (!bad.length) {
    parts.push('All three sensors are working.')
  } else {
    parts.push(`${bad.map(cap).join(' and ')} ${bad.length > 1 ? 'are' : 'is'} not reliable.`)
    if (est.length) parts.push(`${est.map(cap).join(' and ')} ${est.length > 1 ? 'are' : 'is'} being estimated from the other sensors.`)
  }
  return parts.join(' ')
}

export function Overview({ frame, history, events, actions }) {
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

  const S = frame.sensors
  const h = frame.health || {}
  const col = condColor(h.condition)
  const working = MODALITIES.filter((m) => S[m].available).length
  const failing = MODALITIES.filter((m) => S[m].status !== 'online')
  const recon = MODALITIES.filter((m) => S[m].source === 'reconstructed')
  const conf = recon.length
    ? recon.reduce((a, m) => a + (S[m].reconstruction?.confidence ?? 0), 0) / recon.length
    : null
  const recent = [...(events || [])].reverse().slice(0, 5)
  const levelCol = (l) => (l === 'critical' ? C.bad : l === 'warning' ? C.warn : C.observed)

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#1c2636] px-4 py-3" style={{ borderLeft: `4px solid ${col}`, background: `${col}12` }}>
        <div className="text-base font-semibold sm:text-lg">{plainStatus(frame)}</div>
        {frame.explanation?.headline && <div className="mt-1 text-xs text-slate-400">{frame.explanation.headline}</div>}
      </div>

      <div className="grid grid-cols-3 gap-2 sm:gap-4">
        {MODALITIES.map((m) => {
          const s = S[m]
          const [tag, tagCol] = TAG[s.source] || TAG.unavailable
          return (
            <div key={m} className="rounded-lg border border-[#1c2636] bg-[#0f1520] p-2 sm:p-3"
              style={{ borderTop: `3px solid ${statusColor(s.status)}` }}>
              <div className="text-xs font-medium sm:text-sm">{cap(m)}</div>
              <div className="mt-1"><Badge color={tagCol}>{tag}</Badge></div>
              <div className="mt-2 h-1.5 rounded bg-[#1c2636]">
                <div className="h-1.5 rounded" style={{ width: `${Math.round((s.reliability ?? 0) * 100)}%`, background: statusColor(s.status) }} />
              </div>
              <div className="mt-1 text-[10px] text-slate-500 sm:text-xs">trust {pct(s.reliability)} · {s.status}</div>
            </div>
          )
        })}
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Panel title="Machine health">
          <Gauge score={h.health_score} condition={h.condition} />
          <div className="mt-3 flex justify-center">
            <Badge color={col}>{h.available ? h.condition : 'not assessable'}</Badge>
          </div>
          <div className="mt-3 text-center text-xs text-slate-500">
            Judged from: {(h.sensors_used || []).join(', ') || 'no sensors'}
          </div>
        </Panel>
        <Panel title="Health score over time" className="lg:col-span-2">
          <ResponsiveContainer width="100%" height={210}>
            <LineChart data={history} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={C.grid} strokeDasharray="3 3" />
              <XAxis dataKey="t" tick={chartTick} />
              <YAxis domain={[0, 100]} width={34} tick={chartTick} />
              <Tooltip contentStyle={chartTip} />
              <ReferenceLine y={70} stroke={C.warn} strokeDasharray="4 4" label={{ value: 'warning', fill: C.warn, fontSize: 10 }} />
              <ReferenceLine y={35} stroke={C.bad} strokeDasharray="4 4" label={{ value: 'critical', fill: C.bad, fontSize: 10 }} />
              <Line dataKey="health_score" name="Estimated health score" stroke={C.observed} dot={false}
                strokeWidth={2} isAnimationActive={false} connectNulls={false} />
            </LineChart>
          </ResponsiveContainer>
          <div className="mt-1 text-xs text-slate-500">
            Simulation ground truth right now: <b>{frame.ground_truth?.condition}</b> (a real machine would not have this).
          </div>
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel title="What just happened">
          {recent.length === 0 ? (
            <div className="text-sm text-slate-500">Nothing yet. Pick a scenario in the demo bar above.</div>
          ) : (
            <ul className="space-y-2 text-sm">
              {recent.map((e) => (
                <li key={e.id} className="flex gap-2">
                  <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full" style={{ background: levelCol(e.level) }} />
                  <span className="text-slate-300">{e.message}</span>
                </li>
              ))}
            </ul>
          )}
        </Panel>
        <Panel title="At a glance">
          <div className="grid grid-cols-3 gap-2 text-center">
            <div>
              <div className="text-2xl font-semibold" style={{ color: working === 3 ? C.ok : working === 0 ? C.bad : C.warn }}>{working}/3</div>
              <div className="text-xs text-slate-500">sensors working</div>
            </div>
            <div>
              <div className="text-2xl font-semibold" style={{ color: failing.length ? C.warn : C.ok }}>{failing.length}</div>
              <div className="text-xs text-slate-500">sensor problems</div>
            </div>
            <div>
              <div className="text-2xl font-semibold" style={{ color: C.recon }}>{conf == null ? '—' : pct(conf)}</div>
              <div className="text-xs text-slate-500">estimate confidence</div>
            </div>
          </div>
        </Panel>
      </div>
    </div>
  )
}