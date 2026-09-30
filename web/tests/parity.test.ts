// The browser engine against scout.search on the real bundle: every player,
// with and without filters. Local only -- the data isn't in git. Run
//   python scripts/export_site.py --parity && npm run test:parity
import { existsSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Engine, type Bundle } from '../src/engine/engine'
import { differences, type Expected } from './check'

const data = new URL('../public/data/', import.meta.url)
const expectedFile = new URL('../.parity/expected.json', import.meta.url)
const available = existsSync(expectedFile) && existsSync(new URL('players.json', data))
const read = (u: URL) => JSON.parse(readFileSync(u, 'utf8'))

describe.skipIf(!available)('engine matches scout.search on the real bundle', () => {
  it('gives the same answer for every player and filter', () => {
    const bundle: Bundle = {
      meta: read(new URL('meta.json', data)),
      players: read(new URL('players.json', data)),
      vectors: read(new URL('vectors.json', data)),
    }
    const engine = new Engine(bundle)
    const expected: Expected[] = read(expectedFile)
    const diffs = expected.flatMap((e) => differences(engine, e, 10))
    console.log(`${expected.length} answers compared, ${diffs.length} differences`)
    expect(diffs.slice(0, 20)).toEqual([])
  })
})
