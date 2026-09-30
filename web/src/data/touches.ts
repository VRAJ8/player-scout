// Touch maps (scout/touchmap.py via scout/site_export.touches): loaded the
// first time a page asks for one, then kept. Only player pages need them, so
// they stay out of the bundle every page loads.
import { useEffect, useState } from 'react'

/** Must match TOUCH_LEVELS in scout/site_export.py. */
export const TOUCH_LEVELS = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'

export type TouchMap = {
  /** touches in his style window */
  n: number
  cols: number
  rows: number
  /** 0-1 of his busiest cell; rows from his left touchline, each from his own goal line */
  cells: Float32Array
  /** % in own / middle / final third, then left / centre / right */
  zones: number[]
}

type Doc = { grid: [number, number]; players: Record<string, [number, string, number[]]> }

export function decode(doc: Doc): Map<number, TouchMap> {
  const [cols, rows] = doc.grid
  const top = TOUCH_LEVELS.length - 1
  const out = new Map<number, TouchMap>()
  for (const [id, [n, s, zones]] of Object.entries(doc.players)) {
    const cells = new Float32Array(s.length)
    for (let i = 0; i < s.length; i++) cells[i] = TOUCH_LEVELS.indexOf(s[i]) / top
    out.set(Number(id), { n, cols, rows, cells, zones })
  }
  return out
}

let pending: Promise<Map<number, TouchMap>> | null = null

function load() {
  pending ??= fetch('/data/touches.json')
    .then((r) => {
      if (!r.ok) throw new Error(`touch maps: HTTP ${r.status}`)
      return r.json() as Promise<Doc>
    })
    .then(decode)
    .catch((e) => {
      pending = null // let the next page try again
      throw e
    })
  return pending
}

export type TouchState = { status: 'loading' } | { status: 'error' } | { status: 'ready'; map: TouchMap | null }

/** A player's touch map; `map: null` when he has none. */
export function useTouchMap(id: number | null): TouchState {
  const [all, setAll] = useState<Map<number, TouchMap> | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let live = true
    load().then((m) => live && setAll(m), () => live && setFailed(true))
    return () => { live = false }
  }, [])
  if (failed) return { status: 'error' }
  if (!all) return { status: 'loading' }
  return { status: 'ready', map: id == null ? null : all.get(id) ?? null }
}
