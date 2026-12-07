import { ArchitectureDiagram } from './ArchitectureDiagram'
import { useState } from 'react'
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine,
  BarChart, Bar,
} from 'recharts'
import { Play, Pause, RotateCcw, SkipForward } from 'lucide-react'
import { MODALITIES } from './api'
import {
  C, Panel, Badge, Stat, Empty, Gauge, Waveform, TraceChart, btn, btnPrimary, fmt, pct, cap, abbr,
  condColor, statusColor, sourceColor, chartTip, chartTick,
} from './components'
import RealDataPanel from './RealDataPanel'

const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null)

function Waiting({ actions }) {
  return (
    <Panel title="No data yet">
      <p className="mb-4 text-sm text-slate-400">
        The simulated machine is paused. Press Start for a live feed, or Step for one window at a time.
      </p>
      <div className="flex gap-2">
        <button className={btnPrimary} onClick={actions.start}><Play size={14} /> Start</button>
        <button className={btn} onClick={actions.step}><SkipForward size={14} /> Step</button>
      </div>
    </Panel>
  )
}

const text = (x) => (typeof x === 'string' ? x : x?.message ?? JSON.stringify(x))

// ---------------------------------------------------------------- Overview
export function Overview({ frame, history, actions }) {
  if (!frame) return <Waiting actions={actions} />
  const h = frame.health || {}
  const S = frame.sensors
  const available = MODALITIES.filter((m) => S[m].available).length
  const failing = MODALITIES.filter((m) => S[m].status !== 'online')
  const recon = MODALITIES.filter((m) => S[m].source === 'reconstructed')
  const conf = recon.length ? mean(recon.map((m) => S[m].reconstruction?.confidence ?? 0)) : null
  const ex = frame.explanation
  return (
    <div className="space-y-4">
      {ex && (
        <div className="rounded-lg border px-4 py-3 text-sm"
          style={{ borderColor: `${condColor(h.condition)}55`, background: `${condColor(h.condition)}11` }}>
          <span className="font-semibold">{ex.headline}</span>
        </div>
      )}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <Panel title="Machine health" className="lg:row-span-2">
          <Gauge score={h.health_score} condition={h.condition} />
          <div className="mt-3 flex justify-center">
            <Badge color={condColor(h.condition)}>{h.available ? h.condition : 'not assessable'}</Badge>
          </div>
          <div className="mt-3 text-center text-xs text-slate-500">
            Based on: {(h.sensors_used || []).join(', ') || 'no sensors'}<br />Method: {h.method || '—'}
          </div>
        </Panel>
        <Stat label="Sensor availability" value={`${available} / 3`} sub="sensors delivering usable data"
          color={available === 3 ? C.ok : available === 0 ? C.bad : C.warn} />
        <Stat label="Active failures" value={failing.length} sub={failing.length ? failing.join(', ') : 'none'}
          color={failing.length ? C.warn : C.ok} />
        <Stat label="Reconstruction confidence" value={conf == null ? '—' : pct(conf)}
          sub={recon.length ? `${recon.join(', ')} reconstructed` : 'nothing being reconstructed'}
          color={C.recon} />
        <Panel title="Health score over time" className="lg:col-span-3">
          <ResponsiveContainer width="100%" height={200}>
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
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {MODALITIES.map((m) => (
          <Panel key={m} title={m} right={<Badge color={statusColor(S[m].status)}>{S[m].status}</Badge>}>
            <div className="flex items-center justify-between text-sm">
              <Badge color={sourceColor(S[m].source)}>{S[m].source}</Badge>
              <span className="text-slate-400">reliability {fmt(S[m].reliability)}</span>
            </div>
            {S[m].injected_fault && (
              <div className="mt-2 text-xs text-amber-300">Injected fault: {S[m].injected_fault.kind}</div>
            )}
          </Panel>
        ))}
      </div>
    </div>
  )
}

// ---------------------------------------------------------- Live monitoring
export function Live({ frame, actions }) {
  if (!frame) return <Waiting actions={actions} />
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
      {MODALITIES.map((m) => {
        const s = frame.sensors[m]
        const k = s.trace
        return (
          <Panel key={m} title={`${m} sensor`} right={<Badge color={statusColor(s.status)}>{s.status}</Badge>}>
            <div className="mb-2 flex items-center justify-between">
              <Badge color={sourceColor(s.source)}>{s.source}</Badge>
              {s.injected_fault && <Badge color={C.warn}>fault: {s.injected_fault.kind}</Badge>}
            </div>
            <div className="rounded border border-[#1c2636] bg-[#0a0e14] p-2">
              <Waveform wave={s.waveform} color={s.status === 'online' ? C.observed : C.warn} />
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-center text-xs">
              <div><div className="text-slate-500">Reliability</div><div className="text-base">{fmt(s.reliability)}</div></div>
              <div><div className="text-slate-500">Fusion weight</div><div className="text-base">{fmt(s.weight)}</div></div>
              <div>
                <div className="text-slate-500">{k.feature}</div>
                <div className="text-base" style={{ color: s.source === 'reconstructed' ? C.recon : C.observed }}>
                  {fmt(s.source === 'observed' ? k.observed : k.reconstructed, 3)}
                </div>
              </div>
            </div>
            {s.source === 'reconstructed' && (
              <div className="mt-2 text-xs text-amber-300">
                Value is RECONSTRUCTED, not measured. Interval {fmt(k.lower, 3)} – {fmt(k.upper, 3)}.
              </div>
            )}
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

// ------------------------------------------------------- Sensor intelligence
export function Intelligence({ frame, actions }) {
  if (!frame) return <Waiting actions={actions} />
  const ex = frame.explanation
  const S = frame.sensors
  const fusion = frame.fusion || {}
  const rec = frame.recovery?.state || {}
  const z = fusion.consistency_z || {}
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <div className="rounded-lg border border-[#38bdf8]/30 bg-[#38bdf8]/10 px-4 py-3 text-sm xl:col-span-2">
        <b className="text-sky-200">In one sentence: </b>
        {(() => {
          const lost = MODALITIES.filter((m) => S[m].status !== 'online')
          const est = MODALITIES.filter((m) => S[m].source === 'reconstructed')
          if (!lost.length) return 'All sensors are healthy, so the decision uses all three, weighted by how informative each one is.'
          if (lost.length === 3) return 'No sensor is working, so the system cannot judge the machine and will not invent a value.'
          const names = lost.map(cap).join(' and ')
          const est_text = est.length
            ? `${est.map(cap).join(' and ')} ${est.length > 1 ? 'are' : 'is'} estimated from the remaining sensors, with the confidence shown below. `
            : ''
          return `${names} ${lost.length > 1 ? 'are' : 'is'} not trustworthy, so ${lost.length > 1 ? 'they were' : 'it was'} left out of the decision. ${est_text}The machine condition is judged from the sensors that still work.`
        })()}
      </div>
      <Panel title="System explanation (generated from live backend results)">
        {ex ? (
          <div className="space-y-3 text-sm">
            <div className="flex items-start gap-2">
              <Badge color={ex.level === 'critical' ? C.bad : ex.level === 'warning' ? C.warn : C.ok}>{ex.level}</Badge>
              <span className="font-semibold">{ex.headline}</span>
            </div>
            {ex.details?.length > 0 && (
              <ul className="list-disc space-y-1 pl-5 text-slate-300">{ex.details.map((d, i) => <li key={i}>{text(d)}</li>)}</ul>
            )}
            {ex.recommendations?.length > 0 && (
              <div>
                <div className="mb-1 text-[11px] font-semibold uppercase tracking-widest text-slate-500">Recommendations</div>
                <ul className="list-disc space-y-1 pl-5 text-slate-300">{ex.recommendations.map((d, i) => <li key={i}>{text(d)}</li>)}</ul>
              </div>
            )}
            <div className="text-xs text-slate-500">{ex.basis}</div>
          </div>
        ) : <Empty>No explanation in this frame.</Empty>}
      </Panel>

      <Panel title="Adaptive fusion weights">
        <div className="space-y-3">
          {MODALITIES.map((m) => (
            <div key={m}>
              <div className="mb-1 flex justify-between text-xs">
                <span>{cap(m)} <span className="text-slate-500">({S[m].source})</span></span>
                <span>weight {fmt(fusion.weights?.[m] ?? S[m].weight)} · reliability {fmt(S[m].reliability)}</span>
              </div>
              <div className="h-2 rounded bg-[#1c2636]">
                <div className="h-2 rounded" style={{ width: `${Math.round((fusion.weights?.[m] ?? S[m].weight ?? 0) * 100)}%`, background: C.observed }} />
              </div>
            </div>
          ))}
          <p className="text-xs text-slate-500">Weight = reliability × how informative the sensor is about severity. Reconstructed sensors get weight 0: they add no new evidence.</p>
        </div>
        {fusion.alerts?.length > 0 && (
          <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-amber-300">{fusion.alerts.map((a, i) => <li key={i}>{text(a)}</li>)}</ul>
        )}
        {Object.keys(z).length > 0 && (
          <div className="mt-3 text-xs text-slate-400">
            Cross-sensor consistency (z-scores, flag above 3):{' '}
            {Object.entries(z).map(([k, v]) => `${k}: ${typeof v === 'number' ? fmt(v, 1) : JSON.stringify(v)}`).join(' · ')}
          </div>
        )}
      </Panel>

      {MODALITIES.map((m) => {
        const s = S[m]
        const r = s.reconstruction
        return (
          <Panel key={m} title={`${m} — reconstruction`} right={<Badge color={sourceColor(s.source)}>{s.source}</Badge>}>
            {r && r.available ? (
              <div className="space-y-2 text-sm">
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div><div className="text-xs text-slate-500">Confidence</div><div className="text-lg" style={{ color: C.recon }}>{pct(r.confidence)}</div></div>
                  <div><div className="text-xs text-slate-500">Uncertainty</div><div className="text-lg">{fmt(r.uncertainty)}</div></div>
                  <div><div className="text-xs text-slate-500">Observed?</div><div className="text-lg text-red-300">{String(r.is_observed)}</div></div>
                </div>
                <div className="text-xs text-slate-400">Inferred from: {r.inputs.join(' + ')} · {r.method}</div>
                {r.notes?.map((n, i) => <div key={i} className="text-xs text-amber-300">• {n}</div>)}
                {r.features && (
                  <div className="max-h-48 overflow-auto rounded border border-[#1c2636]">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-[#0f1520] text-slate-500">
                        <tr><th className="p-1 text-left">Feature</th><th className="p-1 text-right">Estimate</th><th className="p-1 text-right">90% interval</th></tr>
                      </thead>
                      <tbody>
                        {Object.entries(r.features).map(([n, v]) => (
                          <tr key={n} className="border-t border-[#1c2636]">
                            <td className="p-1">{n}</td>
                            <td className="p-1 text-right">{fmt(v.value, 3)}</td>
                            <td className="p-1 text-right text-slate-400">{fmt(v.lower, 3)} – {fmt(v.upper, 3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-sm text-slate-400">
                {s.source === 'observed'
                  ? 'Sensor is online and measured directly — no reconstruction needed.'
                  : r?.notes?.[0] || 'No estimate possible: no other sensor is available.'}
              </div>
            )}
            <div className="mt-2 border-t border-[#1c2636] pt-2 text-xs text-slate-500">
              Recovery phase: <b className="text-slate-300">{rec[m]?.phase ?? '—'}</b>
              {rec[m]?.phase === 'probation' && ` (${rec[m].probation_progress}/5 stable windows)`}
              {rec[m]?.interval_scale > 1 && ` · intervals widened ×${fmt(rec[m].interval_scale)}`}
            </div>
          </Panel>
        )
      })}
    </div>
  )
}

// ----------------------------------------------------------- Reconstruction lab
const MAXV = { noise: 20, drift: 1, dropout: 1 }
const DEF = { noise: 2, drift: 0.05, dropout: 0.3 }

function FaultRow({ sensor, ctl, actions }) {
  const kinds = ctl?.fault_kinds || ['disconnect', 'flatline', 'noise', 'drift', 'dropout']
  const [kind, setKind] = useState('disconnect')
  const [mag, setMag] = useState('')
  const active = ctl?.faults?.[sensor]
  const hasMag = kind in MAXV
  const field = 'rounded border border-[#26354a] bg-[#0a0e14] px-2 py-1 text-xs text-slate-200'
  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-[#1c2636] py-2 last:border-0">
      <div className="w-24 text-sm font-medium">{cap(sensor)}</div>
      {active ? <Badge color={C.warn}>{active.kind}{active.kind in MAXV ? ` ${active.magnitude}` : ''}</Badge> : <Badge color={C.ok}>healthy</Badge>}
      <select className={field} value={kind} onChange={(e) => { setKind(e.target.value); setMag('') }}>
        {kinds.map((k) => <option key={k} value={k}>{k}</option>)}
      </select>
      {hasMag && (
        <input className={`${field} w-24`} type="number" step="any" min="0" max={MAXV[kind]}
          placeholder={`${DEF[kind]} (max ${MAXV[kind]})`} value={mag} onChange={(e) => setMag(e.target.value)} />
      )}
      <button className={btnPrimary} onClick={() => actions.inject(sensor, kind, hasMag && mag !== '' ? Number(mag) : undefined)}>Inject</button>
      <button className={btn} onClick={() => actions.restore(sensor)}>Restore</button>
    </div>
  )
}

const SCENARIOS = [
  ['A', 'Normal operation', 'Healthy machine, all sensors online'],
  ['B', 'Vibration failure', 'Vibration disconnects on a degrading machine'],
  ['C', 'Noisy acoustic', 'Acoustic sensor gets 4× noise'],
  ['D', 'Multiple failure', 'Vibration disconnects, temperature flatlines'],
  ['E', 'Recovery', 'Vibration lost for 12 s, then reconnects'],
]

export function Lab({ frame, history, controls, actions }) {
  const m = frame?.metrics?.reconstruction
  return (
    <div className="space-y-4">
      <Panel title="Run controls">
        <div className="flex flex-wrap items-center gap-2">
          <button className={btnPrimary} onClick={actions.start}><Play size={14} /> Start</button>
          <button className={btn} onClick={actions.pause}><Pause size={14} /> Pause</button>
          <button className={btn} onClick={actions.step}><SkipForward size={14} /> Step</button>
          <button className={btn} onClick={actions.reset}><RotateCcw size={14} /> Reset</button>
          <span className="ml-2 text-xs text-slate-500">Machine profile</span>
          <select className="rounded border border-[#26354a] bg-[#0a0e14] px-2 py-1 text-xs"
            value={controls?.profile || 'healthy'} onChange={(e) => actions.setProfile(e.target.value)}>
            {(controls?.profiles || ['healthy', 'degrading', 'faulty', 'intermittent']).map((p) => <option key={p}>{p}</option>)}
          </select>
        </div>
        <p className="mt-2 text-xs text-slate-500">Use the "degrading" profile for meaningful demos: a healthy machine makes the condition trivially "normal".</p>
      </Panel>

     
      <Panel title="Demo scenarios">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
          {SCENARIOS.map(([id, name, desc]) => (
            <button key={id} onClick={() => actions.scenario(id)}
              className="rounded-md border border-[#26354a] bg-[#142033] p-3 text-left hover:border-[#38bdf8]/60">
              <div className="text-xs font-semibold text-sky-300">Scenario {id}</div>
              <div className="text-sm">{name}</div>
              <div className="mt-1 text-[11px] text-slate-500">{desc}</div>
            </button>
          ))}
        </div>
      </Panel>

      <Panel title="Failure, noise and drift injection (combine freely for multi-failure)"
        right={<button className={btn} onClick={() => actions.restore()}>Restore all</button>}>
        {MODALITIES.map((s) => <FaultRow key={s} sensor={s} ctl={controls} actions={actions} />)}
        <p className="mt-2 text-xs text-slate-500">When paused, press Step to see the effect. Noise magnitude is a multiple of the sensor's healthy noise level.</p>
      </Panel>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        {MODALITIES.map((s) => (
          <Panel key={s} title={`${s}: observed vs reconstructed`}
            right={frame && <Badge color={sourceColor(frame.sensors[s].source)}>{frame.sensors[s].source}</Badge>}>
            <TraceChart history={history} sensor={s} />
            <div className="mt-1 text-[11px] text-slate-500">Key feature: {frame?.sensors[s].trace.feature}. Ground truth is available only because this is a simulation.</div>
          </Panel>
        ))}
      </div>

      <Panel title="Live reconstruction error (scored against simulation ground truth)">
        {m ? (
          <div className="overflow-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-slate-500">
                <tr>
                  <th className="p-2 text-left">Sensor</th><th className="p-2 text-right">Windows reconstructed</th>
                  <th className="p-2 text-right">MAE (key feature)</th><th className="p-2 text-right">RMSE (key feature)</th>
                  <th className="p-2 text-right">NMAE (all features)</th><th className="p-2 text-right">Interval coverage</th>
                </tr>
              </thead>
              <tbody>
                {MODALITIES.map((s) => (
                  <tr key={s} className="border-t border-[#1c2636]">
                    <td className="p-2">{cap(s)} <span className="text-xs text-slate-500">({m[s].key_feature})</span></td>
                    <td className="p-2 text-right">{m[s].windows_reconstructed}</td>
                    <td className="p-2 text-right">{fmt(m[s].mae, 3)}</td>
                    <td className="p-2 text-right">{fmt(m[s].rmse, 3)}</td>
                    <td className="p-2 text-right">{fmt(m[s].nmae_all_features, 3)}</td>
                    <td className="p-2 text-right">
                      {pct(m[s].interval_coverage)}
                      {m[s].windows_reconstructed > 0 && m[s].windows_reconstructed < 30 && <span className="ml-1 text-xs text-amber-300">(few windows)</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-2 text-xs text-slate-500">Figures from a handful of windows are noisy; do not quote them. Reliable numbers are on the Analytics page (held-out test runs).</p>
          </div>
        ) : <Empty>Inject a sensor failure to see live reconstruction error.</Empty>}
      </Panel>
    </div>
  )
}

// ------------------------------------------------------------------ Analytics
function unwrap(evRaw) {
  const ev = evRaw?.results ?? evRaw
  const f = (re) => {
    if (!ev) return null
    const k = Object.keys(ev).find((x) => re.test(x))
    return k ? ev[k] : null
  }
  const recon = f(/recon/i), unc = f(/uncert/i), health = f(/health/i), rec = f(/recov/i)
  return { recon: recon?.results ?? recon, unc: unc?.results ?? unc, health, rec: rec?.results ?? rec }
}

function Bars({ data, keys, colors, unit = '', domain, height = 260 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={C.grid} strokeDasharray="3 3" />
        <XAxis dataKey="name" tick={chartTick} />
        <YAxis width={40} tick={chartTick} domain={domain} unit={unit} />
        <Tooltip contentStyle={chartTip} formatter={(v) => fmt(v, 3)} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {keys.map((k, i) => <Bar key={k} dataKey={k} fill={colors[i]} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer>
  )
}

function AnalyticsBase({ evaluation, frame }) {
  const { recon, unc, health, rec } = unwrap(evaluation)
  if (!evaluation) return <Panel title="Analytics"><Empty>Loading evaluation results from the backend…</Empty></Panel>
  if (!recon && !health) {
    return <Panel title="Analytics"><Empty>Unexpected /api/evaluation format. Keys: {Object.keys(evaluation).join(', ')}</Empty></Panel>
  }

  const reconRows = []
  MODALITIES.forEach((t) => Object.entries(recon?.[t] || {}).forEach(([k, v]) => reconRows.push({
    name: `${abbr(t)}←${abbr(k)}`, target: t, from: k,
    SENTINEL: v.sentinel?.nmae, Ridge: v.ridge?.nmae, 'Mean baseline': v.mean_baseline?.nmae,
    r2: v.sentinel?.r2, r2ridge: v.ridge?.r2, nrmse: v.sentinel?.nrmse,
  })))

  const uncRows = []
  MODALITIES.forEach((t) => Object.entries(unc?.[t] || {}).forEach(([k, v]) => uncRows.push({ target: t, from: k, ...v })))

  const gridRows = Object.entries(health?.removal_grid || {}).map(([k, v]) => ({
    name: abbr(k), 'Majority class': (v.majority?.accuracy ?? 0) * 100, 'Mean imputation': (v.mean_impute?.accuracy ?? 0) * 100,
    'Reconstruct then classify': (v.reconstruct?.accuracy ?? 0) * 100, 'SENTINEL': (v.sentinel_subset?.accuracy ?? 0) * 100,
  }))
  const noiseRows = Object.entries(health?.noise_experiment?.scenarios || {}).map(([k, v]) => ({
    name: k, 'Gated (SENTINEL default)': (v.gated?.accuracy ?? 0) * 100, Fusion: (v.fusion?.accuracy ?? 0) * 100,
    'Trust all sensors': (v.trust_all?.accuracy ?? 0) * 100,
  }))
  const live = frame?.metrics?.condition

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
        All numbers below come from SIMULATED data, measured on held-out test runs (never seen in training). Simulated machines are cleaner than real ones, so real-world accuracy would be lower.
      </div>

      <Panel title="Reconstruction error vs baselines (NMAE, lower is better)">
        <Bars data={reconRows} keys={['SENTINEL', 'Ridge', 'Mean baseline']} colors={[C.observed, C.recon, '#64748b']} />
        <div className="mt-3 overflow-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500">
              <tr><th className="p-1 text-left">Missing ← inputs</th><th className="p-1 text-right">SENTINEL R²</th><th className="p-1 text-right">Ridge R²</th><th className="p-1 text-right">SENTINEL NRMSE</th><th className="p-1 text-right">Verdict</th></tr>
            </thead>
            <tbody>
              {reconRows.map((r) => (
                <tr key={r.name} className="border-t border-[#1c2636]">
                  <td className="p-1">{r.target} ← {r.from}</td>
                  <td className="p-1 text-right">{fmt(r.r2)}</td><td className="p-1 text-right">{fmt(r.r2ridge)}</td>
                  <td className="p-1 text-right">{fmt(r.nrmse)}</td>
                  <td className="p-1 text-right" style={{ color: r.r2 < 0.5 ? C.bad : r.r2 < 0.8 ? C.warn : C.ok }}>
                    {r.r2 < 0.5 ? 'weak' : r.r2 < 0.8 ? 'moderate' : 'good'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">Honest note: a plain Ridge regression is about as accurate as the ExtraTrees ensemble on several cases, and temperature reconstruction is weak. Both beat the mean baseline by a wide margin.</p>
        </div>
      </Panel>

      <Panel title="Uncertainty calibration (target 90% coverage)">
        <div className="overflow-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500">
              <tr><th className="p-1 text-left">Missing ← inputs</th><th className="p-1 text-right">Coverage</th><th className="p-1 text-right">Worst run</th><th className="p-1 text-right">Best run</th><th className="p-1 text-right">Uncertainty</th><th className="p-1 text-right">Confidence</th></tr>
            </thead>
            <tbody>
              {uncRows.map((r) => (
                <tr key={r.target + r.from} className="border-t border-[#1c2636]">
                  <td className="p-1">{r.target} ← {r.from}</td>
                  <td className="p-1 text-right">{pct(r.coverage, 1)}</td>
                  <td className="p-1 text-right text-amber-300">{pct(r.coverage_per_run_min)}</td>
                  <td className="p-1 text-right">{pct(r.coverage_per_run_max)}</td>
                  <td className="p-1 text-right">{fmt(r.uncertainty)}</td><td className="p-1 text-right">{fmt(r.confidence)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">Average coverage is near target, but individual runs vary (see worst run), so intervals are not a guarantee for any one machine.</p>
        </div>
      </Panel>

      <Panel title="Machine-condition accuracy when sensors are missing (%, available sensors on the x-axis)">
        <Bars data={gridRows} keys={['Majority class', 'Mean imputation', 'Reconstruct then classify', 'SENTINEL']}
          colors={['#475569', '#a78bfa', C.recon, C.observed]} unit="%" domain={[0, 100]} />
        <p className="mt-2 text-xs text-slate-500">V = vibration, A = acoustic, T = temperature. Baselines: always predict the most common class; fill missing sensors with training means; reconstruct then classify as if measured.</p>
      </Panel>

      <Panel title="Noisy sensors: accuracy by strategy (%)">
        <Bars data={noiseRows} keys={['Gated (SENTINEL default)', 'Fusion', 'Trust all sensors']} colors={[C.observed, C.recon, C.bad]} unit="%" domain={[0, 100]} />
        <p className="mt-2 text-xs text-slate-500">"Trust all sensors" shows what happens without sensor-health checks. Two noisy sensors at once force SENTINEL down to temperature only, which weakens the estimate.</p>
      </Panel>

      <Panel title="Recovery after reconnect (fresh simulated runs)">
        <div className="overflow-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500">
              <tr><th className="p-1 text-left">Sensor</th><th className="p-1 text-right">NMAE in outage</th><th className="p-1 text-right">NMAE in probation</th><th className="p-1 text-right">Coverage before</th><th className="p-1 text-right">Coverage after</th><th className="p-1 text-right">Worst run before → after</th><th className="p-1 text-right">Avg interval scale</th></tr>
            </thead>
            <tbody>
              {MODALITIES.map((s) => rec?.[s] && (
                <tr key={s} className="border-t border-[#1c2636]">
                  <td className="p-1">{cap(s)}</td><td className="p-1 text-right">{fmt(rec[s].outage_nmae)}</td><td className="p-1 text-right">{fmt(rec[s].probation_nmae)}</td>
                  <td className="p-1 text-right">{pct(rec[s].coverage_before, 1)}</td><td className="p-1 text-right">{pct(rec[s].coverage_after, 1)}</td>
                  <td className="p-1 text-right">{pct(rec[s].worst_before)} → {pct(rec[s].worst_after)}</td><td className="p-1 text-right">×{fmt(rec[s].mean_scale)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">After reconnecting, the sensor is shadow-checked for 5 windows; intervals are widened (never narrowed) where the reconstruction was off.</p>
        </div>
      </Panel>

      {live && (
        <Panel title="This live session">
          <div className="text-sm text-slate-300">
            Condition accuracy so far: <b>{pct(live.accuracy, 1)}</b> over {live.assessed} assessed windows ({live.not_assessed} not assessable).
            <span className="ml-2 text-xs text-slate-500">Trivial on the "healthy" profile; short sessions are noisy.</span>
          </div>
        </Panel>
      )}
    </div>
  )
}

// ----------------------------------------------------------------------- Logs
export function Logs({ events }) {
  const [level, setLevel] = useState('all')
  const rows = [...events].reverse().filter((e) => level === 'all' || e.level === level)
  const col = (l) => (l === 'critical' ? C.bad : l === 'warning' ? C.warn : C.observed)
  return (
    <Panel title="System log" right={
      <select className="rounded border border-[#26354a] bg-[#0a0e14] px-2 py-1 text-xs" value={level} onChange={(e) => setLevel(e.target.value)}>
        {['all', 'info', 'warning', 'critical'].map((l) => <option key={l}>{l}</option>)}
      </select>}>
      {rows.length === 0 ? <Empty>No events yet.</Empty> : (
        <div className="max-h-[70vh] overflow-auto font-mono text-xs">
          {rows.map((e) => (
            <div key={e.id} className="flex flex-wrap gap-x-3 border-b border-[#1c2636] py-1.5">
              <span className="w-14 shrink-0 text-slate-500">t={e.t}</span>
              <span className="w-16 shrink-0 font-semibold uppercase" style={{ color: col(e.level) }}>{e.level}</span>
              <span className="w-28 shrink-0 text-slate-500">{e.source}</span>
              <span className="text-slate-200">{e.message}</span>
            </div>
          ))}
        </div>
      )}
    </Panel>
  )
}

// ------------------------------------------------------------------- Settings
function SettingsBase({ api, connected, controls, actions }) {
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <Panel title="Connection">
        <dl className="space-y-1 text-sm">
          <div className="flex justify-between"><dt className="text-slate-500">Backend URL</dt><dd>{api}</dd></div>
          <div className="flex justify-between"><dt className="text-slate-500">WebSocket</dt><dd style={{ color: connected ? C.ok : C.bad }}>{connected ? 'connected' : 'disconnected'}</dd></div>
          <div className="flex justify-between"><dt className="text-slate-500">Mode</dt><dd>SIMULATION</dd></div>
          <div className="flex justify-between"><dt className="text-slate-500">Machine profile</dt><dd>{controls?.profile ?? '—'}</dd></div>
        </dl>
        <div className="mt-4 flex gap-2">
          <button className={btn} onClick={actions.reset}><RotateCcw size={14} /> Reset simulation</button>
          <button className={btn} onClick={() => actions.restore()}>Restore all sensors</button>
        </div>
      </Panel>
      <Panel title="Known limitations (stated honestly)">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-300">
          <li>All data is simulated; real machinery is noisier and accuracy would be lower.</li>
          <li>Temperature carries little information on its own, so reconstructing it is weak.</li>
          <li>Slow temperature drift on a single sensor cannot be detected.</li>
          <li>Weak noise (about 1× the healthy level on acoustic) goes undetected.</li>
          <li>Interval coverage averages about 90% but varies run to run.</li>
          <li>Two noisy sensors at once reduce the health estimate to temperature only.</li>
          <li>Reconstructed sensors add no new evidence for the health estimate; they keep the picture complete and explain it.</li>
        </ul>
      </Panel>
    </div>
  )
}

export function Analytics(props) {
  return (
    <div className="space-y-6">
      <AnalyticsBase {...props} />
      <RealDataPanel />
    </div>
  )
}

export function SettingsPage(props) {
  return (
    <div className="space-y-6">
      <ArchitectureDiagram />
      <SettingsBase {...props} />
    </div>
  )
}