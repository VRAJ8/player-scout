// Compare the browser engine's answers with scout.search's.
import { Engine, type Filters } from '../src/engine/engine'

export type Expected = {
  player_id: number
  query: { set_pieces?: number; level?: number; max_age?: number; focus?: string }
  ids: number[]
  similarity: number[]
  as: string[]
  rank: number[]
  filters: string[]
  empty_reason: string | null
  notes: string[]
}

const TOLERANCE = 1e-5 // exported vectors are rounded to 6 dp

/** Every way the engine's answer differs from Python's, in words. */
export function differences(engine: Engine, e: Expected, n: number): string[] {
  const f: Filters = {
    setPieces: e.query.set_pieces ?? null, level: e.query.level ?? null,
    maxAge: e.query.max_age ?? null, focus: e.query.focus ?? null,
  }
  const got = engine.search(e.player_id, n, f)
  const where = `${e.player_id} ${JSON.stringify(e.query)}`
  const out: string[] = []
  const ids = got.results.map((r) => r.player_id)
  if (JSON.stringify(ids) !== JSON.stringify(e.ids)) out.push(`${where}: ids ${ids} vs ${e.ids}`)
  else {
    got.results.forEach((r, i) => {
      if (Math.abs(r.similarity - e.similarity[i]) > TOLERANCE) out.push(`${where}: similarity[${i}] ${r.similarity} vs ${e.similarity[i]}`)
      if (r.as !== e.as[i]) out.push(`${where}: as[${i}] ${r.as} vs ${e.as[i]}`)
      if (e.rank.length && r.rank !== e.rank[i]) out.push(`${where}: rank[${i}] ${r.rank} vs ${e.rank[i]}`)
    })
  }
  if (JSON.stringify(got.filters) !== JSON.stringify(e.filters)) out.push(`${where}: filters ${JSON.stringify(got.filters)} vs ${JSON.stringify(e.filters)}`)
  if (got.emptyReason !== e.empty_reason) out.push(`${where}: empty ${got.emptyReason} vs ${e.empty_reason}`)
  if (JSON.stringify(got.notes) !== JSON.stringify(e.notes)) out.push(`${where}: notes ${JSON.stringify(got.notes)} vs ${JSON.stringify(e.notes)}`)
  return out
}
