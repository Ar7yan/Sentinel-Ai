import axios from 'axios'
import { useCallback, useEffect, useRef, useState } from 'react'

export const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

// One id per browser tab (kept across reloads) so every visitor gets their own simulation.
function makeSessionId() {
  const fresh = () => {
    const raw = (globalThis.crypto?.randomUUID?.() || `${Math.random().toString(36).slice(2)}${Date.now().toString(36)}`)
    return `t${raw}`.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64)
  }
  try {
    let v = sessionStorage.getItem('sentinel-sid')
    if (!v || v.length < 8) { v = fresh(); sessionStorage.setItem('sentinel-sid', v) }
    return v
  } catch {
    return fresh()
  }
}
export const SID = makeSessionId()

const WS_URL = API.replace(/^http/, 'ws') + '/ws?sid=' + encodeURIComponent(SID)
export const http = axios.create({ baseURL: API, timeout: 90000, headers: { 'X-Session-Id': SID } })

export const MODALITIES = ['vibration', 'acoustic', 'temperature']
const MAX_HISTORY = 300

export function historyPoint(f) {
  const sensors = {}
  for (const m of MODALITIES) {
    const s = f.sensors?.[m]
    if (!s) continue
    sensors[m] = {
      status: s.status, source: s.source, reliability: s.reliability, weight: s.weight,
      observed: s.trace?.observed ?? null, reconstructed: s.trace?.reconstructed ?? null,
      lower: s.trace?.lower ?? null, upper: s.trace?.upper ?? null, truth: s.trace?.truth ?? null,
    }
  }
  return {
    t: f.t, health_score: f.health?.health_score ?? null, condition: f.health?.condition ?? null,
    true_condition: f.ground_truth?.condition ?? null, sensors,
  }
}

export function useSentinel() {
  const [connected, setConnected] = useState(false)
  const [frame, setFrame] = useState(null)
  const [history, setHistory] = useState([])
  const [events, setEvents] = useState([])
  const [controls, setControls] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [error, setError] = useState(null)
  const [lastUpdate, setLastUpdate] = useState(null)
  const lastT = useRef(null)
  const timer = useRef(null)

  const refreshEvents = useCallback(async () => {
    try {
      const r = await http.get('/api/events', { params: { since: 0 } })
      const list = Array.isArray(r.data) ? r.data : r.data?.events
      if (Array.isArray(list)) setEvents(list.slice(-500))
    } catch { /* ignore */ }
  }, [])

  const onFrame = useCallback((f) => {
    const regressed = lastT.current !== null && f.t <= lastT.current
    lastT.current = f.t
    setFrame(f)
    if (f.controls) setControls(f.controls)
    setLastUpdate(new Date())
    const point = historyPoint(f)
    setHistory((h) => [...(regressed ? [] : h), point].slice(-MAX_HISTORY))
    setEvents((prev) => {
      const base = regressed ? [] : prev
      const seen = new Set(base.map((e) => e.id))
      const fresh = (f.events || []).filter((e) => !seen.has(e.id))
      return fresh.length ? [...base, ...fresh].slice(-500) : base
    })
  }, [])

  // WebSocket with automatic reconnect
  useEffect(() => {
    let cancelled = false
    let ws = null
    let retry = 0
    let reconnectTimer = null

    const connect = () => {
      ws = new WebSocket(WS_URL)
      ws.onopen = () => { retry = 0; setConnected(true); setError(null) }
      ws.onclose = () => {
        setConnected(false)
        if (!cancelled) { retry += 1; reconnectTimer = setTimeout(connect, Math.min(5000, 500 * retry)) }
      }
      ws.onerror = () => ws.close()
      ws.onmessage = (e) => {
        let m
        try { m = JSON.parse(e.data) } catch { return }
        if (m.type === 'hello') {
          const snap = m.snapshot || {}
          if (snap.controls) setControls(snap.controls)
          const hist = m.history || []
          setHistory(hist.slice(-MAX_HISTORY))
          lastT.current = hist.length ? hist[hist.length - 1].t : (snap.frame ? snap.frame.t : null)
          if (snap.frame) { setFrame(snap.frame); setLastUpdate(new Date()) }
          refreshEvents()
        } else if (m.type === 'frame') {
          onFrame(m.frame)
        } else if (m.type === 'controls') {
          const c = m.controls ?? m.data
          if (c) setControls(c)
        } else if (m.type === 'reset') {
          setHistory([]); setEvents([]); setFrame(null); lastT.current = null
          refreshEvents()
        } else if (m.type === 'error') {
          setError(m.message || m.detail || 'Backend error')
        }
      }
    }
    connect()
    return () => { cancelled = true; clearTimeout(reconnectTimer); ws && ws.close() }
  }, [onFrame, refreshEvents])

  useEffect(() => {
    http.get('/api/evaluation').then((r) => setEvaluation(r.data)).catch(() => {})
  }, [])

  // run a REST call, show errors, keep controls fresh
  const act = useCallback(async (fn) => {
    try {
      const r = await fn()
      const d = r?.data
      if (d?.sensors) onFrame(d)
      else if (d && d.faults !== undefined) setControls(d)
      else if (d?.controls) setControls(d.controls)
      setError(null)
      setTimeout(refreshEvents, 300)
      return d
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
      return null
    }
  }, [onFrame, refreshEvents])

  const post = (url, params) => http.post(url, null, { params })

  const actions = {
    start: () => act(() => post('/api/control/start')),
    pause: () => act(() => post('/api/control/pause')),
    reset: () => act(() => post('/api/control/reset')),
    step: () => act(() => post('/api/step')),
    setProfile: (profile) => act(() => post('/api/control/profile', { profile })),
    inject: (sensor, kind, magnitude) => act(() => post(`/api/sensors/${sensor}/fault`, { kind, magnitude })),
    restore: (sensor) => act(() => post(sensor ? `/api/sensors/${sensor}/restore` : '/api/sensors/restore')),
    scenario: async (id) => {
      clearTimeout(timer.current)
      const profile = id === 'A' ? 'healthy' : 'degrading'
      await act(() => post('/api/control/profile', { profile }))
      if (id === 'B' || id === 'D' || id === 'E') await act(() => post('/api/sensors/vibration/fault', { kind: 'disconnect' }))
      if (id === 'C') await act(() => post('/api/sensors/acoustic/fault', { kind: 'noise', magnitude: 4 }))
      if (id === 'D') await act(() => post('/api/sensors/temperature/fault', { kind: 'flatline' }))
      await act(() => post('/api/control/start'))
      if (id === 'E') timer.current = setTimeout(() => act(() => post('/api/sensors/vibration/restore')), 12000)
    },
  }

  return { connected, frame, history, events, controls, evaluation, error, setError, lastUpdate, actions }
}