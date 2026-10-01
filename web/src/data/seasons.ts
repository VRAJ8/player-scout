// Season by season (scout/seasons.py via scripts/export_site.py): each
// completed season's profile, built on that season alone. Loaded the first
// time a player page asks, then kept, like the touch maps.
import { useEffect, useState } from 'react'

/** One season: what he played, and his profile when he cleared the bar. */
export type Season = {
  season: string
  team: string
  league: string
  minutes: number
  apps: number
  /** null below the season's minutes and starts bar: no profile */
  role: string | null
  /** trait-group percentiles 0-100, in `Doc.buckets` order */
  groups: number[] | null
  npxg90: number | null
  xa90: number | null
  /** the player he played most like that season, in his main role */
  like: { player: string; id: number; sim: number } | null
  /** where his previous season's self ranks among everyone in his role */
  self: { rank: number; pool: number } | null
}

type Row = [string, string, string, number, number, string | null, number[] | null,
  number | null, number | null, [string, number, number] | null, [number, number] | null]

type Doc = {
  seasons: string[]
  buckets: string[]
  window: { min_minutes: number; min_starts: number }
  players: Record<string, Row[]>
}

export type Seasons = { seasons: string[]; buckets: string[]; minMinutes: number; minStarts: number; rows: Season[] }

function decode(doc: Doc, id: number): Seasons {
  const rows = (doc.players[String(id)] ?? []).map(([season, team, league, minutes, apps, role, groups, npxg90, xa90, like, self]) => ({
    season, team, league, minutes, apps, role, groups, npxg90, xa90,
    like: like && { player: like[0], id: like[1], sim: like[2] },
    self: self && { rank: self[0], pool: self[1] },
  }))
  return { seasons: doc.seasons, buckets: doc.buckets, minMinutes: doc.window.min_minutes, minStarts: doc.window.min_starts, rows }
}

let pending: Promise<Doc> | null = null

function load() {
  pending ??= fetch('/data/seasons.json')
    .then((r) => {
      if (!r.ok) throw new Error(`seasons: HTTP ${r.status}`)
      return r.json() as Promise<Doc>
    })
    .catch((e) => {
      pending = null // let the next page try again
      throw e
    })
  return pending
}

export type SeasonsState = { status: 'loading' } | { status: 'error' } | { status: 'ready'; data: Seasons }

export function useSeasons(id: number): SeasonsState {
  const [doc, setDoc] = useState<Doc | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let live = true
    load().then((d) => live && setDoc(d), () => live && setFailed(true))
    return () => { live = false }
  }, [])
  if (failed) return { status: 'error' }
  if (!doc) return { status: 'loading' }
  return { status: 'ready', data: decode(doc, id) }
}
