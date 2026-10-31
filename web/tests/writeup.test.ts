// The write-up page renders docs/player-or-team.md (src/data/writeup.ts):
// the real file, so a typo in a figure marker or a link the site can't
// follow fails here, not on the live page.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { FIGURES, parse, REPO } from '../src/data/writeup'

const source = readFileSync(new URL('../../docs/player-or-team.md', import.meta.url), 'utf8')

describe('the write-up as a page', () => {
  const doc = parse(source)
  const html = doc.blocks.map((b) => (b.kind === 'html' ? b.html : '')).join('')

  it('draws its own title and byline, not the markdown’s', () => {
    expect(doc.title).toMatch(/^Player or team\?/)
    expect(doc.byline[0]).toBe('Vraj Patel')
    expect(html).not.toContain('<h1')
    expect(html).not.toContain('Vraj Patel')
  })

  it('puts every chart the text marks where it marks it', () => {
    const figures = doc.blocks.filter((b) => b.kind === 'figure').map((b) => b.name)
    expect(figures).toEqual([...FIGURES])
    // the traits table is GitHub's fallback: on the site, the chart replaces it
    expect(html).not.toContain('<th>trait group</th>')
    expect(html).toContain('<h2 id="where-the-team-lives">')
  })

  it('sends links into the repository to GitHub', () => {
    expect(html).not.toContain('href="../')
    expect(html).toContain(`href="${REPO}scout/football_panel.yaml"`)
  })

  it('lists every section once, by an id its heading carries', () => {
    const ids = doc.sections.map((s) => s.id)
    expect(new Set(ids).size).toBe(ids.length)
    for (const id of ids) expect(html).toContain(`id="${id}"`)
  })

  it('keeps an unclosed figure from swallowing the text after it', () => {
    const d = parse('# T\n\n*A · B*\n\none\n\n<!-- figure: curve -->\n\ntwo\n\n<!-- figure: traits -->\n\n| a |\n|---|\n| 1 |\n\n<!-- /figure -->\n\nthree\n')
    const text = d.blocks.map((b) => (b.kind === 'html' ? b.html : `[${b.name}]`)).join('')
    expect(text.replace(/\s+/g, '')).toBe('<p>one</p>[curve]<p>two</p>[traits]<p>three</p>')
  })

  it('refuses a figure it doesn’t know', () => {
    expect(() => parse('# T\n\n<!-- figure: nope -->\n')).toThrow(/no figure called "nope"/)
  })
})
