// The browser engine against scout.search, on a synthetic league (CI-safe:
// no real data). Regenerate with `python -m scout.engine_fixture`.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { allocate, Engine, fixed, type Bundle } from '../src/engine/engine'
import { differences, type Expected } from './check'

const fixture = JSON.parse(readFileSync(new URL('./fixtures/synthetic.json', import.meta.url), 'utf8')) as {
  n: number; bundle: Bundle; expected: Expected[]
}

describe('engine matches scout.search on the synthetic league', () => {
  const engine = new Engine(fixture.bundle)

  it('gives the same answer to every query', () => {
    const diffs = fixture.expected.flatMap((e) => differences(engine, e, fixture.n))
    expect(diffs).toEqual([])
    expect(fixture.expected.length).toBeGreaterThan(250)
  })

  it('covers the hard cases', () => {
    expect(fixture.expected.some((e) => e.empty_reason)).toBe(true)
    expect(fixture.expected.some((e) => e.notes.length)).toBe(true)
    expect(fixture.bundle.players.some((p) => p.roles.length === 3)).toBe(true)
  })
})

describe('helpers', () => {
  it('allocates slots like ScoutIndex._allocate', () => {
    expect(allocate(10, [7 / 13, 6 / 13])).toEqual([5, 5])
    expect(allocate(10, [9 / 13, 4 / 13])).toEqual([7, 3])
    expect(allocate(10, [0.25, 0.375, 0.375])).toEqual([2, 4, 4])
    expect(allocate(2, [0.9, 0.05, 0.05])).toEqual([2, 0, 0])
  })

  it("formats like Python's f-strings, exact halves to even", () => {
    expect(fixed(0.125, 2)).toBe('0.12')   // toFixed gives 0.13
    expect(fixed(0.375, 2)).toBe('0.38')
    expect(fixed(1.08, 2)).toBe('1.08')
    expect(fixed(64, 0)).toBe('64')
    expect(fixed(NaN, 2)).toBe('nan')
  })
})
