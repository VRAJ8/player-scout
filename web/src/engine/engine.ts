// Player search in the browser: a port of scout/search.py and
// ScoutIndex.find (scout/similarity.py), run on the static bundle written by
// scripts/export_site.py. The two are checked against each other: on a
// synthetic fixture in CI (engine.test.ts) and on the real bundle locally
// (parity.test.ts, after `export_site.py --parity`). Change one, change both.

export type Feature = { key: string; label: string; bucket: string; bucket_label: string }

export type BundleMeta = {
  players: number
  leagues: string[]
  seasons: string[]
  matches: number
  latest_match: string | null
  window: number
  features: Feature[]
  pool: number
  generated_at: string
}

export type PlayerRec = {
  player_id: number
  player: string
  team: string
  league: string
  role: string
  age: number | null
  minutes: number | null
  matches_in_window: number | null
  npxg90: number | null
  xa90: number | null
  sp_90: number | null
  sp_ch100: number | null
  sp_pct: number | null
  sp_deliveries: number | null
  sp_chances: number | null
  sp_big_chances: number | null
  fk_shots: number | null
  fk_goals: number | null
  roles: string[]
  pct: (number | null)[]
  xy?: [number, number]
}

// [player_id, role group, share of his starts, is his main role, weighted style vector]
export type VectorRow = [number, string, number, boolean, number[]]

export type Bundle = { meta: BundleMeta; players: PlayerRec[]; vectors: VectorRow[] }

export type Hit = PlayerRec & { similarity: number; as: string; rank?: number }

export type Filters = {
  maxAge?: number | null; setPieces?: number | null; level?: number | null
  /** a trait group (meta.features[].bucket) to count FOCUS_FACTOR times */
  focus?: string | null
}

/** ScoutIndex's FOCUS_FACTOR: a focused search counts one trait group this many times. */
export const FOCUS_FACTOR = 3

export type SearchResult = {
  player: PlayerRec
  results: Hit[]
  filters: string[]
  emptyReason: string | null
  notes: string[]
}

type Row = { id: number; group: string; weight: number; v: Float64Array; norm: number }

export class Engine {
  readonly meta: BundleMeta
  readonly players = new Map<number, PlayerRec>()
  private byGroup = new Map<string, Row[]>()
  private byPlayer = new Map<number, Row[]>() // main role first, as ScoutIndex.rows()

  constructor(bundle: Bundle) {
    this.meta = bundle.meta
    for (const p of bundle.players) this.players.set(p.player_id, p)
    // Export order is index order, which decides ties the way the index does.
    for (const [id, group, weight, , vec] of bundle.vectors) {
      const v = Float64Array.from(vec)
      const row: Row = { id, group, weight, v, norm: Math.hypot(...v) }
      if (!this.byGroup.has(group)) this.byGroup.set(group, [])
      this.byGroup.get(group)!.push(row)
      if (!this.byPlayer.has(id)) this.byPlayer.set(id, [])
      this.byPlayer.get(id)!.push(row)
    }
  }

  player(id: number): PlayerRec {
    const p = this.players.get(id)
    if (!p) throw new Error(`player not found: ${id}`)
    return p
  }

  /** The n most similar players. A player in several roles gets each role a
   * share of n by his starts there, ordered by rank within role. */
  find(id: number, n = 10, filters: Filters = {}): Hit[] {
    const me = this.player(id)
    const mine = this.byPlayer.get(id)!
    const scale = filters.focus ? this.focusScale(filters.focus) : null
    const perRole: Hit[][] = mine.map((r) => {
      const group = this.byGroup.get(r.group)!
      const k = Math.min(group.length, Math.max(n * 6, 60)) // over-fetch, then filter
      const nearest = group
        .map((g) => ({ g, sim: scale ? scaledCosine(r, g, scale) : cosine(r, g) }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, k)
      return nearest
        .filter(({ g }) => g.id !== id)
        .map(({ g, sim }) => ({ ...this.player(g.id), similarity: sim, as: r.group }))
        .filter((h) => keep(h, me, filters))
    })

    const slots = allocate(n, mine.map((r) => r.weight))
    const taken = new Set<number>()
    const picks: { hit: Hit; order: number }[] = []
    perRole.forEach((hits, i) => {
      const fresh = hits.filter((h) => !taken.has(h.player_id)).slice(0, slots[i])
      fresh.forEach((hit, j) => picks.push({ hit, order: (j + 0.5) / Math.max(slots[i], 1) }))
      fresh.forEach((h) => taken.add(h.player_id))
    })
    const short = n - picks.length
    if (short > 0) {
      const seen = new Set(taken)
      const rest = perRole.flat().sort((a, b) => b.similarity - a.similarity)
        .filter((h) => !seen.has(h.player_id) && seen.add(h.player_id))
        .slice(0, short)
      rest.forEach((hit, j) => picks.push({ hit, order: 1 + j })) // after every slotted pick
    }
    return picks.sort((a, b) => a.order - b.order).map((p) => p.hit).slice(0, n)
  }

  /** Everyone else in a role, closest to this player's row there first: the
   * ranking find() takes its slice of. Null if he has no row in that role. */
  ranked(id: number, group: string): { id: number; similarity: number }[] | null {
    const me = this.byPlayer.get(id)?.find((r) => r.group === group)
    if (!me) return null
    return this.byGroup.get(group)!
      .filter((g) => g.id !== id)
      .map((g) => ({ id: g.id, similarity: cosine(me, g) }))
      .sort((a, b) => b.similarity - a.similarity)
  }

  /** Squared per-feature multipliers for a focus (squared: both sides are scaled). */
  private focusScale(focus: string): Float64Array {
    if (!this.meta.features.some((f) => f.bucket === focus)) throw new Error(`unknown focus: ${focus}`)
    return Float64Array.from(this.meta.features, (f) => (f.bucket === focus ? FOCUS_FACTOR ** 2 : 1))
  }

  /** scout.search.focus_text */
  focusText(focus: string): string {
    const label = this.meta.features.find((f) => f.bucket === focus)!.bucket_label
    return `focused on ${label.toLowerCase()}, which counts ${FOCUS_FACTOR}x`
  }

  /** scout.search.search: plain, or filtered within his POOL closest. */
  search(id: number, n = 10, f: Filters = {}): SearchResult {
    const me = this.player(id)
    const maxAge = f.maxAge ?? null
    const focus = f.focus ?? null
    const focused = focus ? [this.focusText(focus)] : []
    if (f.setPieces == null && f.level == null) {
      const results = this.find(id, n, { maxAge, focus })
      return {
        player: me, results, filters: focused, notes: [],
        emptyReason: results.length ? null
          : `No one else in his role (${me.role}) clears the minutes and starts floors.`,
      }
    }
    const pool = this.find(id, this.meta.pool, { maxAge, focus }).map((h, i) => ({ ...h, rank: i + 1 }))
    const filters: string[] = [...focused]
    let ok = pool.map(() => true)
    let bar: number | null = null
    if (f.setPieces != null) {
      const sp = f.setPieces
      ok = ok.map((k, i) => k && ge(pool[i].sp_pct, sp))
      filters.push(`set-piece takers at or above the ${sp}th percentile`)
    }
    if (f.level != null) {
      bar = (f.level / 100) * xgi(me)
      const b = bar
      ok = ok.map((k, i) => k && xgi(pool[i]) >= b)
      filters.push(`at ${f.level}%+ of his npxG+xA per 90 (${fixed(xgi(me), 2)} -> ${fixed(bar, 2)}+)`)
    }
    const results = pool.filter((_, i) => ok[i]).slice(0, n)
    const notes: string[] = []
    if (f.level != null) {
      // pandas sums a row's NaNs as 0, then takes the median.
      const peers = [...this.players.values()].filter((p) => p.role === me.role)
        .map((p) => (p.npxg90 ?? 0) + (p.xa90 ?? 0))
      const m = median(peers)
      if (xgi(me) < m) {
        notes.push(`his npxG+xA per 90 is below the ${me.role} median (${fixed(m, 2)}), so matching it is a low bar.`)
      }
    }
    return {
      player: me, results, filters, notes,
      emptyReason: results.length ? null : emptyReason(pool, f.setPieces ?? null, bar, this.meta.pool),
    }
  }

  /** Similarity in a role both share: A's main role, else B's, else any. */
  similarity(a: number, b: number): { similarity: number; role: string } | null {
    const ra = this.byPlayer.get(a)!, rb = this.byPlayer.get(b)!
    const bGroups = new Set(rb.map((r) => r.group))
    const shared = ra.map((r) => r.group).filter((g) => bGroups.has(g))
    if (!shared.length) return null
    const group = [ra[0].group, rb[0].group, ...shared].find((g) => shared.includes(g))!
    return {
      similarity: cosine(ra.find((r) => r.group === group)!, rb.find((r) => r.group === group)!),
      role: group,
    }
  }

  /** Two players feature by feature, in within-role percentiles. */
  compare(a: number, b: number) {
    const pa = this.player(a).pct, pb = this.player(b).pct
    return this.meta.features.map((f, i) => ({
      ...f, pct_a: pa[i], pct_b: pb[i],
      gap: pa[i] == null || pb[i] == null ? null : Math.abs(pa[i]! - pb[i]!),
    }))
  }
}

function cosine(a: Row, b: Row): number {
  let dot = 0
  for (let i = 0; i < a.v.length; i++) dot += a.v[i] * b.v[i]
  return dot / (a.norm * b.norm)
}

/** Cosine with every feature scaled on both sides: s2 holds the squared scales. */
function scaledCosine(a: Row, b: Row, s2: Float64Array): number {
  let dot = 0, na = 0, nb = 0
  for (let i = 0; i < a.v.length; i++) {
    dot += a.v[i] * b.v[i] * s2[i]
    na += a.v[i] * a.v[i] * s2[i]
    nb += b.v[i] * b.v[i] * s2[i]
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb))
}

function keep(h: Hit, _me: PlayerRec, f: Filters): boolean {
  // Ages are ages today, as in ScoutIndex.find. A missing age fails the filter.
  if (f.maxAge) return h.age != null && h.age <= f.maxAge
  return true
}

/** ScoutIndex's _allocate: n slots by weight (largest remainder), one each if n allows. */
export function allocate(n: number, weights: number[]): number[] {
  const total = weights.reduce((s, w) => s + w, 0)
  const raw = weights.map((w) => (n * w) / total)
  const slots = raw.map(Math.floor)
  const order = raw.map((_, i) => i).sort((i, j) => -(raw[i] - slots[i]) - -(raw[j] - slots[j]))
  for (const i of order.slice(0, n - slots.reduce((s, x) => s + x, 0))) slots[i] += 1
  if (n >= slots.length) {
    while (slots.some((s) => s === 0)) {
      slots[slots.indexOf(Math.max(...slots))] -= 1
      slots[slots.indexOf(Math.min(...slots))] += 1
    }
  }
  return slots
}

export function xgi(p: { npxg90: number | null; xa90: number | null }): number {
  return p.npxg90 == null || p.xa90 == null ? NaN : p.npxg90 + p.xa90
}

function ge(v: number | null, bar: number): boolean {
  return v != null && v >= bar
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

function emptyReason(pool: Hit[], spPct: number | null, bar: number | null, size: number): string {
  const parts: string[] = []
  if (spPct != null) {
    const rated = pool.filter((h) => h.sp_pct != null)
    const best = Math.max(...rated.map((h) => h.sp_pct!))
    parts.push(`${pool.filter((h) => ge(h.sp_pct, spPct)).length} reach the set-piece bar; `
      + (rated.length ? `${rated.length} have 30+ deliveries, the best at the ${fixed(best, 0)}th percentile`
        : 'none has 30+ deliveries'))
  }
  if (bar != null) {
    const x = pool.map(xgi)
    parts.push(`${x.filter((v) => v >= bar).length} reach the level bar; the best produces ${fixed(maxSkipNaN(x), 2)}`)
  }
  return `None of his ${size} closest pass. ` + parts.join('. ') + '.'
}

function maxSkipNaN(xs: number[]): number {
  const v = xs.filter((x) => !Number.isNaN(x))
  return v.length ? Math.max(...v) : NaN
}

/** Python's f"{x:.{d}f}": like toFixed, except an exact binary half (0.125)
 * rounds to even, where toFixed rounds it up. */
export function fixed(x: number, d: number): string {
  if (Number.isNaN(x)) return 'nan'
  const exact = Math.abs(x).toFixed(Math.min(100, d + 60))
  const [whole, frac] = exact.split('.')
  if (/^50*$/.test(frac.slice(d))) {
    const kept = d ? `${whole}.${frac.slice(0, d)}` : whole
    if (Number(kept.at(-1)) % 2 === 0) return (x < 0 ? '-' : '') + kept
  }
  // On the magnitude: toFixed resolves a tie toward +infinity, which for a
  // negative odd half would round toward zero.
  return (x < 0 ? '-' : '') + Math.abs(x).toFixed(d)
}
