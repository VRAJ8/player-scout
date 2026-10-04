// The browser engine against scout.search on the real bundle: every player,
// with and without filters. Local only -- the data isn't in git. Run
//   python scripts/export_site.py --parity && npm run test:parity
import { existsSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Engine, type Bundle } from '../src/engine/engine'
import { differences, type Expected } from './check'

const data = new URL('../public/data/', import.meta.url)
const read = (u: URL) => JSON.parse(readFileSync(u, 'utf8'))

// The day's index and the season view (last 38 matches), each against its own answers.
const views = [
  { name: 'the 15-match index', dir: data, answers: new URL('../.parity/expected.json', import.meta.url) },
  { name: 'the season view', dir: new URL('season/', data), answers: new URL('../.parity/expected_season.json', import.meta.url) },
]

for (const view of views) {
  const ready = existsSync(view.answers) && existsSync(new URL('players.json', view.dir))
  describe.skipIf(!ready)(`engine matches scout.search on ${view.name}`, () => {
    it('gives the same answer for every player and filter', () => {
      const bundle: Bundle = {
        meta: read(new URL('meta.json', view.dir)),
        players: read(new URL('players.json', view.dir)),
        vectors: read(new URL('vectors.json', view.dir)),
      }
      const engine = new Engine(bundle)
      const expected: Expected[] = read(view.answers)
      const diffs = expected.flatMap((e) => differences(engine, e, 10))
      console.log(`${view.name}: ${expected.length} answers compared, ${diffs.length} differences`)
      expect(diffs.slice(0, 20)).toEqual([])
    })
  })
}
