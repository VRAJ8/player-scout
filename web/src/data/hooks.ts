import { useContext } from 'react'
import type { Engine, PlayerRec } from '../engine/engine'
import { DataContext, type State } from './context'

export function useData(): State {
  return useContext(DataContext)
}

/** The engine, or null while it loads. */
export function useEngine(): Engine | null {
  const s = useData()
  return s.status === 'ready' ? s.engine : null
}

const fold = (s: string) => s.normalize('NFKD').replace(/[̀-ͯ]/g, '').toLowerCase()

/** Name search, accent-insensitive: names starting with the query first, then
 * the busiest players. Mirrors /api/players. */
export function findPlayers(engine: Engine, q: string, limit = 8): PlayerRec[] {
  const needle = fold(q.trim())
  if (needle.length < 2) return []
  const hits: { p: PlayerRec; prefix: boolean }[] = []
  for (const p of engine.players.values()) {
    const name = fold(p.player)
    if (name.includes(needle)) hits.push({ p, prefix: name.startsWith(needle) })
  }
  hits.sort((a, b) => Number(b.prefix) - Number(a.prefix) || (b.p.minutes ?? 0) - (a.p.minutes ?? 0))
  return hits.slice(0, limit).map((h) => h.p)
}

export type Bucket = { bucket: string; label: string; pct: number; features: { key: string; label: string; pct: number }[] }

/** A player's within-role percentiles, grouped into the model's trait groups. */
export function profile(engine: Engine, player: PlayerRec): Bucket[] {
  const out: Bucket[] = []
  engine.meta.features.forEach((f, i) => {
    let b = out.find((x) => x.bucket === f.bucket)
    if (!b) out.push((b = { bucket: f.bucket, label: f.bucket_label, pct: 0, features: [] }))
    b.features.push({ key: f.key, label: f.label, pct: player.pct[i] ?? 0.5 })
  })
  for (const b of out) b.pct = b.features.reduce((s, f) => s + f.pct, 0) / b.features.length
  return out
}
