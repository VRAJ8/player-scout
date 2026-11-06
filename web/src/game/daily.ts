// Blind Scout, the daily game: one hidden player a day, the same for everyone.
// Name anyone and the engine says how close that player's style is; every
// wrong guess unseals more of the file. The rules live here, apart from React,
// so the tests can play them. It runs on the season view (the last 38 matches,
// /data/season/*), not the 15-match one: a fan guesses the player they know,
// and on form alone Olise was 56th for Saka; over a season he is 14th.
import type { Engine, PlayerRec } from '../engine/engine'
import { POOL } from './pool'

export const MAX_GUESSES = 8

const DAY = 86_400_000
const FILE_ONE = Date.UTC(2026, 10, 6)

/** Today's file. It turns over at midnight UTC, so everyone is on the same one. */
export function fileNumber(now: number): number {
  return Math.max(1, Math.floor((now - FILE_ONE) / DAY) + 1)
}

export function msToNextFile(now: number): number {
  return DAY - (now % DAY)
}

/** A file's hidden player: its place in the pool, or the next one still in
 * the index, so a player who drops out doesn't leave a hole. */
export function targetOf(n: number, inIndex: (id: number) => boolean, pool = POOL): number | null {
  for (let i = 0; i < pool.length; i++) {
    const id = pool[(n - 1 + i) % pool.length][0]
    if (inIndex(id)) return id
  }
  return null
}

export type Band = 'cold' | 'tepid' | 'warm' | 'hot' | 'found'

export type Closeness = {
  id: number
  /** 0-100, 100 only for the hidden player himself */
  heat: number
  band: Band
  verdict: string
  /** Where the engine ranks him in the role he shares with the hidden player;
   * null if they share none. */
  rank: number | null
  of: number | null
}

const IN_ROLE = { floor: 35, top: 99 }
const OTHER_ROLE_TOP = 60 // "warm": another role never reads hot

/** 1 for first, 0 for last, and most of the room near the top: being 5th
 * rather than 15th matters more than 300th rather than 310th. */
const nearness = (rank: number, of: number) => (of > 1 ? 1 - Math.log(rank) / Math.log(of) : 1)

export function band(heat: number): Band {
  if (heat >= 100) return 'found'
  return heat >= 70 ? 'hot' : heat >= 50 ? 'warm' : heat >= 30 ? 'tepid' : 'cold'
}

function inRoleVerdict(rank: number, heat: number): string {
  if (rank <= 3) return 'Nearly the same player'
  if (rank <= 10) return 'One of the closest matches'
  if (heat >= 55) return 'Very much this type'
  if (heat >= 44) return 'Right job, different habits'
  return 'Same job, nothing alike'
}

function otherRoleVerdict(gap: number): string {
  if (gap <= 0.1) return 'Another role, right next door'
  if (gap <= 0.4) return 'Another role, not far off'
  if (gap <= 0.7) return 'Another role, a long way off'
  return 'Wrong end of the pitch'
}

export type RoleGap = (a: string, b: string) => number

/** How far apart two roles sit, 0 to 1: the distance between their centres on
 * the style map, as a share of the widest. One dot's long-range position means
 * little (t-SNE keeps neighbours, not distances), but a whole role's holds:
 * winger to No. 10 is 0.03, CM to DM 0.07, striker to centre-back 1. */
export function roleGaps(players: Pick<PlayerRec, 'role' | 'xy'>[]): RoleGap {
  const sums = new Map<string, [number, number, number]>()
  for (const { role, xy } of players) {
    if (!xy) continue
    const s = sums.get(role) ?? [0, 0, 0]
    sums.set(role, [s[0] + xy[0], s[1] + xy[1], s[2] + 1])
  }
  const centre = new Map([...sums].map(([r, [x, y, n]]) => [r, [x / n, y / n]]))
  const between = (a: string, b: string) => {
    const [p, q] = [centre.get(a), centre.get(b)]
    return p && q ? Math.hypot(p[0] - q[0], p[1] - q[1]) : 0
  }
  const roles = [...centre.keys()]
  const widest = Math.max(1e-9, ...roles.flatMap((a) => roles.map((b) => between(a, b))))
  return (a, b) => between(a, b) / widest
}

/** Scores guesses against one hidden player. Within a role this is the
 * engine's own ranking, so anyone on his list reads hot. The engine doesn't
 * compare across roles (a good player is high in most things for his role, so
 * Kane looks more like Rice than Wirtz), so a guess from another role says
 * only how far apart the two roles are, nothing about the player. */
export function scorer(engine: Engine, target: number, gap: RoleGap): (id: number) => Closeness {
  const me = engine.player(target)
  const lists = new Map<string, number[]>()
  const list = (role: string) => {
    if (!lists.has(role)) lists.set(role, engine.ranked(target, role)!.map((r) => r.id))
    return lists.get(role)!
  }

  return (id) => {
    if (id === target) return { id, heat: 100, band: 'found', verdict: 'Identified', rank: null, of: null }
    const shared = engine.similarity(target, id)
    if (shared) {
      const order = list(shared.role)
      const rank = order.indexOf(id) + 1
      const heat = IN_ROLE.floor + (IN_ROLE.top - IN_ROLE.floor) * nearness(rank, order.length)
      return { id, heat, band: band(heat), verdict: inRoleVerdict(rank, heat), rank, of: order.length }
    }
    const roles = engine.player(id).roles
    const away = Math.min(...me.roles.flatMap((a) => roles.map((b) => gap(a, b))))
    const heat = OTHER_ROLE_TOP * (1 - away)
    return { id, heat, band: band(heat), verdict: otherRoleVerdict(away), rank: null, of: null }
  }
}

export type ClueKey = 'touches' | 'role' | 'shape' | 'standouts' | 'league' | 'output' | 'likes' | 'club'

/** In the order they unseal: one to start, then one per wrong guess, so the
 * last guess is made with the whole file open. */
export const CLUES: readonly { key: ClueKey; title: string }[] = [
  { key: 'touches', title: 'Where the ball finds this player' },
  { key: 'role', title: 'Role' },
  { key: 'shape', title: 'Style shape' },
  { key: 'standouts', title: 'What stands out' },
  { key: 'league', title: 'League and age' },
  { key: 'output', title: 'Output per 90' },
  { key: 'likes', title: 'Plays like' },
  { key: 'club', title: 'Club' },
]

export function cluesOpen(wrong: number, done: boolean): number {
  return done ? CLUES.length : Math.min(CLUES.length, wrong + 1)
}

export const BAND_COLORS: Record<Band, string> = {
  cold: '#4f8dff', tepid: '#ffd84d', warm: '#ff9d42', hot: '#ff5f5f', found: '#3cf0a0',
}

const SQUARES: Record<Band, string> = { cold: '🟦', tepid: '🟨', warm: '🟧', hot: '🟥', found: '🟩' }

/** The result to pass on: how the search went, and no name. */
export function shareText(n: number, guesses: Closeness[], won: boolean): string {
  const score = won ? guesses.length : 'X'
  return [
    `Blind Scout No. ${n}  ${score}/${MAX_GUESSES}`,
    guesses.map((g) => SQUARES[g.band]).join(''),
    `https://playslike.vercel.app/daily?n=${n}`,
  ].join('\n')
}
