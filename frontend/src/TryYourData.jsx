import { useRef, useState } from 'react'
import { Download, Upload } from 'lucide-react'
import { API, http, MODALITIES } from './api'
import { Panel, Badge, Stat, Empty, TraceChart, btn, btnPrimary, C, condColor, statusColor, fmt, cap, pct } from './components'

const sensorColor = { observed: C.observed, reconstructed: C.recon, unavailable: C.bad }

export function TryYourData() {
  const input = useRef(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [name, setName] = useState('')
  const [result, setResult] = useState(null)

  const upload = async (file) => {
    if (!file) return
    setErr(null); setResult(null); setName(file.name)
    if (file.size > 12_000_000) { setErr('File too large (limit 12 MB).'); return }
    setBusy(true)
    try {
      const text = await file.text()
      const r = await http.post('/api/analyze-csv', text, {
        headers: { 'Content-Type': 'text/csv' }, transformRequest: [(d) => d],
      })
      setResult(r.data)
    } catch (e) {
      setErr(e.response?.data?.detail || e.message)
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }

  const history = (result?.windows || []).map((w) => ({
    t: w.t,
    sensors: Object.fromEntries(MODALITIES.map((m) => {
      const s = w.sensors[m]
      return [m, { observed: s.observed, reconstructed: s.reconstructed, lower: s.lower, upper: s.upper, truth: null }]
    })),
  }))
  const last = result?.windows?.[result.windows.length - 1]

  return (
    <>
      <Panel title="How it works">
        <div className="space-y-2 text-sm text-slate-300">
          <p>
            Upload a CSV with columns <b>vibration</b>, <b>acoustic</b> and <b>temperature</b>. Each column is a run of consecutive samples;
            one window is 2000 / 8000 / 10 samples (1 second). SENTINEL checks every sensor, reconstructs any that are missing or
            unreliable, and judges the machine condition, using the same trained models as the live demo.
          </p>
          <p>
            Easiest way to try it: download a sample, then <b>delete the vibration column</b> (or clear its values) and upload it again to
            watch SENTINEL rebuild it.
          </p>
          <p className="text-amber-200/90">
            Honest limit: the models were trained on SIMULATED signals. Data from a real machine in a different scale or sample rate will
            usually be flagged as unreliable or misjudged until the models are retrained on that machine. Nothing is stored.
          </p>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <a className={btn} href={`${API}/api/sample-csv?profile=degrading&windows=12`}><Download size={14} /> Sample: machine degrading</a>
          <a className={btn} href={`${API}/api/sample-csv?profile=healthy&windows=12`}><Download size={14} /> Sample: healthy machine</a>
          <button className={btnPrimary} disabled={busy} onClick={() => input.current?.click()}>
            <Upload size={14} /> {busy ? 'Analysing…' : 'Upload CSV'}
          </button>
          <input ref={input} type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => upload(e.target.files?.[0])} />
          {name && <span className="text-xs text-slate-500">{name}</span>}
        </div>
      </Panel>

      {err && <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2 text-sm text-red-200">{String(err)}</div>}
      {busy && <Panel><Empty>Running the SENTINEL pipeline… (the free server can take a few seconds)</Empty></Panel>}

      {result && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Windows analysed" value={result.summary.windows} sub={`columns: ${result.summary.columns_found.join(', ')}`} />
            <Stat label="Latest condition" value={last?.condition ? cap(last.condition) : 'Not assessed'}
              color={condColor(last?.condition)} sub={last?.health_score != null ? `health ${fmt(last.health_score, 0)}/100` : ''} />
            <Stat label="Sensors missing" value={result.summary.columns_missing.length}
              sub={result.summary.columns_missing.join(', ') || 'none'} color={result.summary.columns_missing.length ? C.recon : C.ok} />
            <Stat label="Reconstructed windows"
              value={MODALITIES.reduce((a, m) => a + result.summary.reconstructed_windows[m], 0)}
              sub="estimates, not measurements" color={C.recon} />
          </div>

          <Panel title="Machine condition over the file">
            <div className="flex flex-wrap gap-1">
              {result.windows.map((w) => (
                <div key={w.t} title={`window ${w.t}: ${w.condition || 'not assessed'}`}
                  className="h-7 w-5 rounded" style={{ background: condColor(w.condition), opacity: w.condition ? 0.85 : 0.25 }} />
              ))}
            </div>
            <div className="mt-2 text-xs text-slate-500">
              Green normal · amber warning · red critical · faint = not assessed. Normal {result.summary.conditions.normal},
              warning {result.summary.conditions.warning}, critical {result.summary.conditions.critical}.
            </div>
          </Panel>

          {MODALITIES.map((m) => (
            <Panel key={m} title={`${cap(m)}: observed vs reconstructed (key feature)`}
              right={<Badge color={result.summary.columns_missing.includes(m) ? C.recon : C.observed}>
                {result.summary.columns_missing.includes(m) ? 'not supplied' : 'supplied'}</Badge>}>
              <TraceChart history={history} sensor={m} showTruth={false} height={180} />
            </Panel>
          ))}

          <Panel title="Window by window">
            <div className="max-h-96 overflow-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs text-slate-500">
                    <th className="py-1 pr-3">Window</th><th className="pr-3">Condition</th><th className="pr-3">Health</th>
                    {MODALITIES.map((m) => <th key={m} className="pr-3">{cap(m)}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {result.windows.map((w) => (
                    <tr key={w.t} className="border-t border-white/5 text-slate-200">
                      <td className="py-1.5 pr-3 tabular-nums">{w.t}</td>
                      <td className="pr-3" style={{ color: condColor(w.condition) }}>{w.condition ? cap(w.condition) : 'n/a'}</td>
                      <td className="pr-3 tabular-nums">{w.health_score != null ? fmt(w.health_score, 0) : '—'}</td>
                      {MODALITIES.map((m) => {
                        const s = w.sensors[m]
                        return (
                          <td key={m} className="pr-3">
                            <span style={{ color: statusColor(s.status) }}>{s.status}</span>
                            <span className="ml-1 text-xs" style={{ color: sensorColor[s.source] }}>
                              {s.source === 'reconstructed' ? `est. ${pct(s.confidence)} conf.` : s.source === 'observed' ? 'measured' : 'no data'}
                            </span>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <Panel title="Read this">
            <ul className="list-disc space-y-1 pl-5 text-xs text-slate-400">
              {result.notes.map((n) => <li key={n}>{n}</li>)}
            </ul>
          </Panel>
        </>
      )}
    </>
  )
}