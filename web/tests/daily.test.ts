// Blind Scout's rules, played on the synthetic league.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Engine, type Bundle } from '../src/engine/engine'
import { band, CLUES, cluesOpen, fileNumber, MAX_GUESSES, msToNextFile, roleGaps, scorer, shareText, targetOf, type Closeness } from '../src/game/daily'
import { POOL } from '../src/game/pool'
import { streak } from '../src/game/store'

const { bundle } = JSON.parse(readFileSync(new URL('./fixtures/synthetic.json', import.meta.url), 'utf8')) as { bundle: Bundle }
// the fixture has no style map: put each role at its own place on a line
const place: Record<string, number> = { CB: 0, DM: 8, CM: 10 }
const placed = { ...bundle, players: bundle.players.map((p) => ({ ...p, xy: [place[p.role], 0] as [number, number] })) }
const engine = new Engine(placed)
const gap = roleGaps(placed.players)
const single = placed.players.find((p) => p.roles.length === 1 && p.role === 'CB')!
const other = placed.players.find((p) => !p.roles.includes('CB'))!
const closeness = (heat: number): Closeness => ({ id: 1, heat, band: band(heat), verdict: '', rank: null, of: null })

describe('files', () => {
  const day = (d: string) => Date.parse(d)

  it('turn over at midnight UTC', () => {
    expect(fileNumber(day('2026-11-06T00:00:00Z'))).toBe(1)
    expect(fileNumber(day('2026-11-06T23:59:59Z'))).toBe(1)
    expect(fileNumber(day('2026-11-07T00:00:00Z'))).toBe(2)
    expect(fileNumber(day('2026-12-06T12:00:00Z'))).toBe(31)
    expect(msToNextFile(day('2026-11-06T23:00:00Z'))).toBe(3_600_000)
  })

  it('start at No. 1 however early the clock', () => {
    expect(fileNumber(day('2026-11-01T00:00:00Z'))).toBe(1)
  })

  it('take the next player still in the index, and wrap', () => {
    const pool = [[10, 'a'], [20, 'b'], [30, 'c']] as const
    expect(targetOf(2, () => true, pool)).toBe(20)
    expect(targetOf(2, (id) => id !== 20, pool)).toBe(30)
    expect(targetOf(3, (id) => id === 10, pool)).toBe(10)
    expect(targetOf(4, () => true, pool)).toBe(10)
    expect(targetOf(1, () => false, pool)).toBeNull()
  })

  it('come from a pool with no one in it twice', () => {
    const ids = POOL.map(([id]) => id)
    expect(new Set(ids).size).toBe(ids.length)
    expect(ids.length).toBeGreaterThan(300)
  })
})

describe('closeness', () => {
  const score = scorer(engine, single.player_id, gap)

  it('marks the hidden player found, and nobody else', () => {
    expect(score(single.player_id)).toMatchObject({ heat: 100, band: 'found' })
    for (const p of placed.players) if (p.player_id !== single.player_id) expect(score(p.player_id).band).not.toBe('found')
  })

  it('follows the engine within a role, closest hottest', () => {
    const order = engine.ranked(single.player_id, 'CB')!
    const heats = order.map((r) => score(r.id).heat)
    expect(heats).toEqual([...heats].sort((a, b) => b - a))
    expect(score(order[0].id)).toMatchObject({ rank: 1, of: order.length })
    expect(heats[0]).toBeGreaterThanOrEqual(90)
    expect(heats.at(-1)).toBeCloseTo(35)
    expect(order[0].id).toBe(engine.find(single.player_id, 1)[0].player_id)
  })

  it('tops out at warm from another role, however near the role', () => {
    const away = placed.players.filter((p) => !p.roles.includes('CB')).map((p) => score(p.player_id))
    expect(away.length).toBeGreaterThan(3)
    for (const g of away) {
      expect(g.rank).toBeNull()
      expect(g.heat).toBeLessThanOrEqual(60)
    }
  })

  it('says only how far apart the roles are for another role', () => {
    expect(gap('CB', 'CM')).toBe(1)
    expect(gap('CB', 'CB')).toBe(0)
    expect(gap('DM', 'CM')).toBeCloseTo(0.2)
    const far = placed.players.filter((p) => p.roles.length === 1 && p.role === 'CM').map((p) => score(p.player_id))
    expect(new Set(far.map((g) => g.heat)).size).toBe(1) // not a claim about any one of them
    expect(far[0]).toMatchObject({ heat: 0, band: 'cold', verdict: 'Wrong end of the pitch' })
    const near = scorer(engine, placed.players.find((p) => p.roles.length === 1 && p.role === 'CM')!.player_id, gap)
    const dm = placed.players.find((p) => p.roles.length === 1 && p.role === 'DM')!
    expect(near(dm.player_id)).toMatchObject({ band: 'tepid', verdict: 'Another role, not far off' })
  })

  it('compares a hybrid in the role both share', () => {
    const hybrid = placed.players.find((p) => p.roles.length > 1)!
    const peer = placed.players.find((p) => p.player_id !== hybrid.player_id && p.roles.includes(hybrid.roles[1]) && !p.roles.includes(hybrid.roles[0]))!
    expect(scorer(engine, hybrid.player_id, gap)(peer.player_id).rank).not.toBeNull()
  })

  it('has no rank in a role the player has no row in', () => {
    expect(engine.ranked(other.player_id, 'CB')).toBeNull()
  })
})

describe('clues', () => {
  it('open one at the start and one per wrong guess, the whole file for the last guess', () => {
    expect(CLUES).toHaveLength(MAX_GUESSES)
    expect(cluesOpen(0, false)).toBe(1)
    expect(cluesOpen(3, false)).toBe(4)
    expect(cluesOpen(MAX_GUESSES - 1, false)).toBe(CLUES.length)
    expect(cluesOpen(1, true)).toBe(CLUES.length)
  })
})

describe('the shared result', () => {
  it('shows the search and never the name', () => {
    const text = shareText(12, [closeness(20), closeness(45), closeness(60), closeness(80), closeness(100)], true)
    expect(text).toBe('Blind Scout No. 12  5/8\n🟦🟨🟧🟥🟩\nhttps://playslike.vercel.app/daily?n=12')
  })

  it('scores a lost file X', () => {
    expect(shareText(3, Array.from({ length: MAX_GUESSES }, () => closeness(10)), false).split('\n')[0]).toBe('Blind Scout No. 3  X/8')
  })
})

describe('the streak', () => {
  const won = { ids: [1], won: true }, lost = { ids: [1], won: false }

  it('counts back from today, and today unplayed does not break it', () => {
    expect(streak({ 8: won, 9: won, 10: won }, 10)).toBe(3)
    expect(streak({ 8: won, 9: won }, 10)).toBe(2)
    expect(streak({ 8: won, 9: won, 10: { ids: [1, 2] } }, 10)).toBe(2)
  })

  it('stops at a loss or a missed day', () => {
    expect(streak({ 7: won, 8: lost, 9: won, 10: won }, 10)).toBe(2)
    expect(streak({ 8: won, 10: won }, 10)).toBe(1)
    expect(streak({ 9: won, 10: lost }, 10)).toBe(0)
    expect(streak({ 8: won }, 10)).toBe(0)
  })
})
