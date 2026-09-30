// The touch-map decoder against scout.site_export.touches, on a map with
// cells in known places. Regenerate with `python -m scout.engine_fixture`.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { decode, TOUCH_LEVELS } from '../src/data/touches'

const fixture = JSON.parse(readFileSync(new URL('./fixtures/touches.json', import.meta.url), 'utf8')) as {
  doc: Parameters<typeof decode>[0]
  expect: { id: number; n: number; zeros: number; cells: { row: number; col: number; value: number }[] }
}

describe('touch maps decode as scout.site_export encodes them', () => {
  const map = decode(fixture.doc).get(fixture.expect.id)!

  it('puts each cell where it is on the pitch, attacking right, his left on top', () => {
    expect(map.n).toBe(fixture.expect.n)
    for (const { row, col, value } of fixture.expect.cells) {
      // within half a level of the exact share of his busiest cell
      expect(Math.abs(map.cells[row * map.cols + col] - value)).toBeLessThanOrEqual(0.5 / (TOUCH_LEVELS.length - 1))
    }
    expect(map.cells.filter((v) => v === 0).length).toBe(fixture.expect.zeros)
  })

  it('keeps the exact zone shares', () => {
    expect(map.zones).toEqual(fixture.doc.players[String(fixture.expect.id)][2])
  })
})
