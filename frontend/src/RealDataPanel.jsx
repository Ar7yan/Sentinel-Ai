import { useEffect, useState } from 'react'
import axios from 'axios'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const pct = (v) => `${(v * 100).toFixed(1)}%`

function Table({ head, rows }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-slate-400">
            {head.map((h, i) => <th key={h} className={`py-1.5 pr-4 font-medium ${i ? 'text-right' : ''}`}>{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r[0]} className="border-t border-white/10 text-slate-200">
              {r.map((c, i) => <td key={i} className={`py-1.5 pr-4 ${i ? 'text-right tabular-nums' : ''}`}>{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function RealDataPanel() {
  const [data, setData] = useState(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    axios.get(`${API}/api/real-data`, { timeout: 90000 }).then((r) => setData(r.data)).catch(() => setErr(true))
  }, [])

  if (err) return null
  if (!data) return <div className="rounded-xl border border-white/10 bg-white/5 p-5 text-slate-400">Loading real-data results…</div>
  if (!data.protocols) return null

  return (
    <div className="rounded-xl border border-white/10 bg-white/5 p-5 space-y-6">
      <div>
        <div className="text-xs tracking-widest text-slate-400">REAL DATA CHECK · IM-VACD PHONE RECORDINGS</div>
        <p className="mt-2 text-sm text-slate-300">
          {data.recordings} real motor recordings ({data.windows} one-second windows). Vibration = phone accelerometer (about 99 Hz),
          sound = phone microphone. Temperature is not in this dataset. Models were retrained on it; recordings were split, not windows.
        </p>
      </div>
      {Object.entries(data.protocols).map(([name, p]) => (
        <div key={name} className="space-y-4">
          <div className="text-base font-semibold text-slate-100">Test on: {name}</div>
          {Object.entries(p.reconstruction).map(([title, res]) => (
            <div key={title}>
              <div className="mb-1 text-sm text-slate-300">Reconstruction: {title} ({res.n_test_recordings} test recordings)</div>
              <Table
                head={['Model', 'R²', 'NMAE (lower is better)']}
                rows={['SENTINEL (ExtraTrees)', 'Ridge', 'Mean baseline'].map((m) => [m, res[m].r2.toFixed(3), res[m].nmae.toFixed(3)])}
              />
              <div className="mt-1 text-xs text-slate-400">
                90% interval coverage {pct(res.interval_coverage)} · worst recording {pct(res.interval_coverage_worst_recording)}
              </div>
            </div>
          ))}
          <div>
            <div className="mb-1 text-sm text-slate-300">Healthy vs faulty decision (balanced accuracy, 50% = chance)</div>
            <Table
              head={['Setting', 'Balanced acc.', 'Macro F1']}
              rows={Object.entries(p.decision).map(([k, v]) => [k, pct(v.balanced_accuracy), v.macro_f1.toFixed(3)])}
            />
          </div>
        </div>
      ))}
      <ul className="list-disc space-y-1 pl-5 text-xs text-slate-400">
        {(data.notes || []).map((n) => <li key={n}>{n}</li>)}
      </ul>
    </div>
  )
}