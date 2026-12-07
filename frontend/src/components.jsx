import {
  ResponsiveContainer, LineChart, Line, ComposedChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from 'recharts'

export const C = {
  observed: '#a78bfa', recon: '#f59e0b', truth: '#9ca3af',
  ok: '#4ade80', warn: '#fbbf24', bad: '#f87171', grid: '#2a2640', muted: '#8b87a3',
}
export const condColor = (c) => (c === 'normal' ? C.ok : c === 'warning' ? C.warn : c === 'critical' ? C.bad : C.muted)
export const statusColor = (s) => (s === 'online' ? C.ok : s === 'degraded' ? C.warn : s === 'offline' ? C.bad : C.muted)
export const sourceColor = (s) => (s === 'observed' ? C.observed : s === 'reconstructed' ? C.recon : C.bad)

export const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d))
export const pct = (v, d = 0) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`)
export const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '')
export const abbr = (s) => String(s).split('+').map((x) => x[0].toUpperCase()).join('+')

export const btn =
  'inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#142033] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-violet-400/50 hover:text-white hover:shadow-[0_0_18px_-6px_rgba(167,139,250,0.7)] disabled:opacity-40 transition'
export const btnPrimary =
  'inline-flex items-center gap-1.5 rounded-lg border border-violet-400/60 bg-gradient-to-b from-violet-400/25 to-fuchsia-500/10 px-3 py-1.5 text-xs font-semibold text-violet-100 hover:from-violet-400/35 hover:shadow-[0_0_22px_-6px_rgba(192,132,252,0.8)] transition'

export function Panel({ title, right, children, className = '' }) {
  return (
    <section className={`overflow-hidden rounded-xl border border-[#1c2636] bg-[#0f1520] ${className}`}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-2 border-b border-[#1c2636] px-4 py-2.5">
          <h3 className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-400">
            <span className="h-3 w-0.5 rounded-full bg-gradient-to-b from-violet-400 to-fuchsia-400" />
            {title}
          </h3>
          {right}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  )
}

export function Badge({ color = C.muted, children, pulse = false }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider"
      style={{ color, background: `${color}1f`, border: `1px solid ${color}55` }}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${pulse ? 'pulse-dot' : ''}`} style={{ background: color, color }} />
      {children}
    </span>
  )
}

export function Stat({ label, value, sub, color }) {
  return (
    <div className="relative overflow-hidden rounded-xl border border-[#1c2636] bg-[#0f1520] p-4">
      <div className="absolute inset-x-0 top-0 h-0.5" style={{ background: `linear-gradient(90deg, ${color || '#a78bfa'}, transparent)` }} />
      <div className="text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-500">{label}</div>
      <div className="font-display mt-1 text-2xl font-semibold" style={{ color: color || '#ede9fe' }}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  )
}

export function Empty({ children }) {
  return <div className="flex h-full min-h-[80px] items-center justify-center text-sm text-slate-500">{children}</div>
}

export function Gauge({ score, condition }) {
  const r = 54
  const circ = 2 * Math.PI * r
  const s = score == null ? 0 : Math.max(0, Math.min(100, score))
  const col = condColor(condition)
  return (
    <div className="relative mx-auto h-40 w-40">
      <svg viewBox="0 0 140 140" className="h-full w-full -rotate-90">
        <circle cx="70" cy="70" r={r} fill="none" stroke="#2a2640" strokeWidth="10" />
        <circle cx="70" cy="70" r={r + 9} fill="none" stroke="#2a2640" strokeWidth="1" strokeDasharray="2 4" />
        <circle
          cx="70" cy="70" r={r} fill="none" stroke={col} strokeWidth="10" strokeLinecap="round"
          strokeDasharray={circ} strokeDashoffset={circ * (1 - s / 100)}
          style={{ transition: 'stroke-dashoffset .8s cubic-bezier(.2,.7,.2,1)', filter: `drop-shadow(0 0 6px ${col}99)` }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <div className="font-display text-4xl font-semibold" style={{ color: col, textShadow: `0 0 18px ${col}55` }}>
          {score == null ? '—' : Math.round(score)}
        </div>
        <div className="text-[10px] uppercase tracking-[0.18em] text-slate-500">health score</div>
      </div>
    </div>
  )
}

const tip = {
  background: 'rgba(12,10,22,0.94)', border: '1px solid rgba(167,139,250,0.25)', borderRadius: 8,
  fontSize: 12, backdropFilter: 'blur(6px)',
}
const tick = { fill: '#8b87a3', fontSize: 10 }

export function Waveform({ wave, color = C.observed, height = 110 }) {
  if (!wave || !wave.values?.length) return <Empty>No signal — sensor unavailable</Empty>
  const data = wave.values.map((v, i) => ({ x: +(i * wave.dt).toFixed(4), v }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
        <XAxis dataKey="x" hide />
        <YAxis domain={['auto', 'auto']} hide />
        <Tooltip contentStyle={tip} formatter={(v) => fmt(v, 3)} labelFormatter={(x) => `${x}s`} />
        <Line dataKey="v" stroke={color} dot={false} strokeWidth={1.4} isAnimationActive={false} name="signal" />
      </LineChart>
    </ResponsiveContainer>
  )
}

export function TraceChart({ history, sensor, showTruth = true, height = 220 }) {
  const data = history.map((p) => {
    const s = p.sensors?.[sensor] || {}
    return {
      t: p.t, observed: s.observed, reconstructed: s.reconstructed, truth: s.truth,
      band: s.lower != null && s.upper != null ? [s.lower, s.upper] : null,
    }
  })
  if (!data.length) return <Empty>Waiting for data…</Empty>
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={C.grid} strokeDasharray="3 3" />
        <XAxis dataKey="t" tick={tick} />
        <YAxis domain={['auto', 'auto']} width={46} tick={tick} tickFormatter={(v) => fmt(v, 2)} />
        <Tooltip
          contentStyle={tip}
          formatter={(v) => (Array.isArray(v) ? v.map((x) => fmt(x, 3)).join(' – ') : fmt(v, 3))}
          labelFormatter={(t) => `window ${t}`}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Area dataKey="band" name="90% interval" stroke="none" fill={C.recon} fillOpacity={0.2} isAnimationActive={false} />
        <Line dataKey="observed" name="Observed" stroke={C.observed} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="reconstructed" name="Reconstructed" stroke={C.recon} strokeWidth={2} dot={false} isAnimationActive={false} />
        {showTruth && (
          <Line dataKey="truth" name="Ground truth (SIMULATION only)" stroke={C.truth} strokeDasharray="4 3"
            strokeWidth={1.2} dot={false} isAnimationActive={false} />
        )}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

export const chartTip = tip
export const chartTick = tick