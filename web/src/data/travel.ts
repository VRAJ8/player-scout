// The transfer test (scout/travel.py via scripts/export_site.py): does a
// player's style survive a change of club? Loaded by the landing page only.
import { useEffect, useState } from 'react'

export type TravelExample = {
  kind: 'still' | 'pulled' | 'changed'
  player_id: number
  player: string
  role: string
  from: string
  to: string
  /** e.g. "2425 -> 2526" */
  seasons: string
  /** where his earlier self ranks among everyone in his role, by similarity to his later self */
  rank: number
  pool: number
  /** the closest earlier player other than himself, and his club then */
  closest: string
  closest_team: string
}

export type Travel = {
  transitions: string[]
  n: { stayer: number; mover: number }
  pool: number
  median_rank: { stayer: number; mover: number }
  league: { same: { n: number; median_rank: number }; other: { n: number; median_rank: number } }
  /** share whose earlier self is among their k closest, k = 1..50 */
  curve: { stayer: number[]; mover: number[]; chance: number[] }
  /** rank correlation of a trait's percentile across consecutive seasons, by trait group */
  traits: { bucket: string; stayer: number; mover: number }[]
  examples: TravelExample[]
}

let pending: Promise<Travel> | null = null

function load() {
  pending ??= fetch('/data/travel.json')
    .then((r) => {
      if (!r.ok) throw new Error(`transfer test: HTTP ${r.status}`)
      return r.json() as Promise<Travel>
    })
    .catch((e) => {
      pending = null
      throw e
    })
  return pending
}

/** The transfer test's summary, or null while it loads or if the export has none. */
export function useTravel(): Travel | null {
  const [doc, setDoc] = useState<Travel | null>(null)
  useEffect(() => {
    let live = true
    load().then((d) => live && setDoc(d), () => {})
    return () => { live = false }
  }, [])
  return doc
}

/** "2425" -> "2024/25" */
export function seasonName(s: string): string {
  return `20${s.slice(0, 2)}/${s.slice(2)}`
}
