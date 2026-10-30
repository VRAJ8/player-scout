// On-ball value (scout/values.py via scripts/export_site.py): attacking VAEP
// in open play per 90 over a player's last 38 matches, as a percentile within
// his role. Only players the season view profiles have one. Loaded the first
// time a player page asks, then kept.
import { useEffect, useState } from 'react'

export type Value = {
  role: string
  minutes: number
  /** 0-100 within his role */
  pct: number
  per90: number
  /** per 90 by part, in the order of PARTS */
  parts: number[]
  median: number
}

type Doc = {
  window: number
  through: string | null
  parts: string[]
  medians: Record<string, number>
  players: Record<string, [string, number, number, number, number[]]>
}

/** Must match PARTS in scout/values.py. */
export const PARTS: Record<string, string> = {
  passing: 'Passing',
  carrying: 'Carrying',
  shooting: 'Shooting',
  winning: 'Winning the ball',
  losing: 'Lost touches & fouls',
}

let pending: Promise<Doc | null> | null = null

function load() {
  // No values.json (an export from before values) comes back as the site's
  // index.html, which isn't JSON: that, like a failed fetch, means none.
  pending ??= fetch('/data/values.json')
    .then((r) => (r.ok ? (r.json() as Promise<Doc>) : null))
    .catch(() => null)
  return pending
}

export type ValueState =
  | { status: 'loading' }
  | { status: 'off' }
  | { status: 'none'; window: number }
  | { status: 'ready'; value: Value; window: number; through: string | null; parts: string[] }

export function useValue(id: number): ValueState {
  const [doc, setDoc] = useState<Doc | null | undefined>(undefined)
  useEffect(() => {
    let live = true
    load().then((d) => live && setDoc(d))
    return () => { live = false }
  }, [])
  if (doc === undefined) return { status: 'loading' }
  if (doc === null) return { status: 'off' }
  const row = doc.players[String(id)]
  if (!row) return { status: 'none', window: doc.window }
  const [role, minutes, pct, per90, parts] = row
  return {
    status: 'ready', window: doc.window, through: doc.through, parts: doc.parts,
    value: { role, minutes, pct, per90, parts, median: doc.medians[role] },
  }
}
