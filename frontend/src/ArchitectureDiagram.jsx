import { Panel, C } from './components'

const STEPS = [
  ['Sensors', 'Vibration, sound and temperature windows (simulated, or an uploaded CSV).', C.observed],
  ['Sensor health monitor', 'Marks each sensor online, degraded or offline: missing data, flat-lined, noisy, or offset.', C.ok],
  ['Reconstruction', 'ExtraTrees estimates the features of any missing or unreliable sensor from the others.', C.recon],
  ['Uncertainty', 'A 90% conformal interval plus a confidence score for every estimate.', C.recon],
  ['Adaptive fusion', 'Trust weights per sensor, lowered when a sensor looks wrong or inconsistent.', C.observed],
  ['Condition estimator', 'Normal, warning or critical from measured values only; estimates are never used as evidence.', C.ok],
  ['Recovery engine', 'A returning sensor is shadow-checked for 5 windows; intervals are only widened, never narrowed.', C.warn],
  ['Dashboard', 'FastAPI and WebSocket feed a React page where observed and reconstructed values are always labelled.', C.observed],
]

export function ArchitectureDiagram() {
  return (
    <Panel title="How SENTINEL works">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(([title, text, color], i) => (
          <div key={title} className="relative rounded-lg border border-white/10 bg-white/5 p-3">
            <div className="flex items-center gap-2">
              <span className="flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-bold text-black"
                style={{ background: color }}>{i + 1}</span>
              <span className="text-sm font-semibold text-slate-100">{title}</span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">{text}</p>
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs text-slate-500">
        Flow: sensors → health check → (reconstruct what is missing) → uncertainty → fusion → condition → dashboard.
        Recovery feeds back into fusion after a sensor reconnects.
      </p>
    </Panel>
  )
}