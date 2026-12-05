import { Play } from 'lucide-react'
import { Panel, Badge, C, btnPrimary, pct, condColor } from './components'

const SCENARIOS = [
  ['A', 'Everything works', 'All three sensors are healthy. This is the baseline to compare against.', 'overview'],
  ['B', 'A sensor dies', 'The vibration sensor disconnects. Watch SENTINEL estimate its readings from the other two sensors (shown in amber).', 'lab'],
  ['C', 'A sensor gets noisy', 'The sound sensor starts producing junk. Watch its trust score drop and the system stop relying on it.', 'intelligence'],
  ['D', 'Two sensors fail', 'Only one sensor is left. The system still answers, but admits it is less sure.', 'intelligence'],
  ['E', 'A sensor comes back', 'Vibration returns. The system double-checks it for a few seconds before trusting it again. Takes about 25 seconds.', 'logs'],
]

function Key({ color, dashed, label, text }) {
  return (
    <div className="flex items-start gap-3">
      <span className="mt-1.5 inline-block h-0.5 w-8 shrink-0"
        style={{ background: dashed ? 'transparent' : color, borderTop: dashed ? `2px dashed ${color}` : 'none' }} />
      <div className="text-sm"><b style={{ color }}>{label}</b> <span className="text-slate-400">{text}</span></div>
    </div>
  )
}

export function Guide({ frame, evaluation, actions, go }) {
  const ev = evaluation?.results ?? evaluation
  const volOnly = ev?.health?.removal_grid?.vibration
  const noisy = ev?.health?.noise_experiment?.scenarios?.['acoustic noise 2x']
  const h = frame?.health

  const run = async (id, target) => {
    go(target)
    await actions.scenario(id)
  }

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <Panel>
        <div className="text-xl font-semibold text-sky-200">What is SENTINEL AI?</div>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          A factory motor is watched by three sensors: <b>vibration</b>, <b>sound</b> and <b>temperature</b>.
          Real sensors break, get noisy or disconnect. Most systems then crash or quietly trust bad data.
          SENTINEL AI notices the problem, <b>estimates what the broken sensor would have said</b> using the other sensors,
          tells you <b>how sure it is</b>, and keeps judging the machine's condition. When the sensor comes back, it checks it before trusting it again.
        </p>
        <p className="mt-2 text-xs text-amber-300">All data here is SIMULATED. No real machine is connected.</p>
        {frame && (
          <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
            <span className="text-slate-500">Right now:</span>
            <Badge color={condColor(h?.condition)}>{h?.available ? h.condition : 'not assessable'}</Badge>
            <span>health {h?.health_score == null ? '—' : Math.round(h.health_score)}/100</span>
            <span className="text-slate-500">·</span>
            <span>{Object.values(frame.sensors).filter((s) => s.available).length} of 3 sensors working</span>
          </div>
        )}
      </Panel>

      <Panel title="Try it: pick a story">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {SCENARIOS.map(([id, name, text, target]) => (
            <div key={id} className="flex flex-col justify-between rounded-md border border-[#26354a] bg-[#142033] p-3">
              <div>
                <div className="text-[11px] font-semibold text-sky-300">SCENARIO {id}</div>
                <div className="text-base font-medium">{name}</div>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">{text}</p>
              </div>
              <button className={`${btnPrimary} mt-3 self-start`} onClick={() => run(id, target)}>
                <Play size={13} /> Run and watch
              </button>
            </div>
          ))}
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Each button restarts the simulated machine and takes you to the page where the effect is easiest to see.
          Use the sidebar to look around freely.
        </p>
      </Panel>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Panel title="How to read the charts">
          <div className="space-y-3">
            <Key color={C.observed} label="Cyan line" text="a value really measured by a working sensor." />
            <Key color={C.recon} label="Amber line + shaded band" text="an ESTIMATE from the other sensors, with the range it should fall in. Never a measurement." />
            <Key color={C.truth} dashed label="Grey dashed line" text="the hidden truth. It exists only because this is a simulation, so you can check the estimate." />
            <div className="flex gap-2 pt-1">
              <Badge color={C.ok}>normal</Badge><Badge color={C.warn}>warning</Badge><Badge color={C.bad}>critical</Badge>
              <span className="text-xs text-slate-500">machine condition</span>
            </div>
          </div>
        </Panel>

        <Panel title="Does it actually work? (measured, SIMULATED data)">
          {volOnly && noisy ? (
            <div className="space-y-3 text-sm">
              <div>
                When only the vibration sensor still works, it classifies the machine correctly{' '}
                <b style={{ color: C.ok }}>{pct(volOnly.sentinel_subset?.accuracy)}</b> of the time, versus{' '}
                <b style={{ color: C.bad }}>{pct(volOnly.mean_impute?.accuracy)}</b> for a system that just fills the gap with an average.
              </div>
              <div>
                With a noisy sound sensor, it stays at{' '}
                <b style={{ color: C.ok }}>{pct(noisy.gated?.accuracy)}</b> versus{' '}
                <b style={{ color: C.bad }}>{pct(noisy.trust_all?.accuracy)}</b> if every sensor is trusted blindly.
              </div>
              <div className="text-xs text-slate-500">
                Tested on machines the models never saw. Simulated machines are cleaner than real ones, so expect lower numbers in real life.
                Full results and honest limitations are under "Proof &amp; Results".
              </div>
            </div>
          ) : <div className="text-sm text-slate-500">Loading results…</div>}
        </Panel>
      </div>
    </div>
  )
}