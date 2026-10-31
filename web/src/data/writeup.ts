// The write-up (docs/player-or-team.md) as a page on the site. One source:
// the markdown GitHub shows is the text the page renders, so the two can't
// drift. Charts go where the text marks them with an HTML comment GitHub
// hides -- <!-- figure: curve --> -- and a block closed by <!-- /figure -->
// is the GitHub fallback the chart replaces (a table of the same numbers).
import { Marked, type Tokens } from 'marked'

export const REPO = 'https://github.com/VRAJ8/player-scout/blob/main/'
export const FIGURES = ['curve', 'traits', 'examples'] as const
export type Figure = (typeof FIGURES)[number]
export type Block = { kind: 'html'; html: string } | { kind: 'figure'; name: Figure }
export type Writeup = {
  title: string
  /** the byline's author and date */
  byline: string[]
  blocks: Block[]
  sections: { id: string; title: string }[]
  minutes: number
}

// The fallback stops at the next figure marker: an unclosed figure must not
// reach ahead for another one's <!-- /figure --> and swallow the text between.
const FIGURE = /<!-- figure: ([\w-]+) -->(?:(?:(?!<!-- figure:)[\s\S])*?<!-- \/figure -->)?/g
const WORDS_PER_MINUTE = 230

export function slug(text: string): string {
  return text.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
}

const marked = new Marked({
  gfm: true,
  renderer: {
    heading({ tokens, depth, text }: Tokens.Heading) {
      return `<h${depth} id="${slug(text)}">${this.parser.parseInline(tokens)}</h${depth}>\n`
    },
    // Links into the repository go to GitHub; links off the site open a new tab.
    link({ href, tokens }: Tokens.Link) {
      const url = href.startsWith('../') ? REPO + href.slice(3) : href
      const external = /^https?:/.test(url) && !url.startsWith('https://playslike.vercel.app')
      return `<a href="${url}"${external ? ' target="_blank" rel="noreferrer"' : ''}>${this.parser.parseInline(tokens)}</a>`
    },
  },
})

export function parse(source: string): Writeup {
  const [, title = ''] = source.match(/^# (.+)$/m) ?? []
  const [, byline = ''] = source.match(/^\*(.+)\*$/m) ?? []
  // The page draws its own title and byline.
  const body = source.replace(/^# .+\n+/, '').replace(/^\*.+\*\n+/, '')
  const blocks: Block[] = []
  let at = 0
  for (const m of body.matchAll(FIGURE)) {
    const name = m[1] as Figure
    if (!FIGURES.includes(name)) throw new Error(`docs/player-or-team.md: no figure called "${m[1]}"`)
    blocks.push({ kind: 'html', html: marked.parse(body.slice(at, m.index), { async: false }) })
    blocks.push({ kind: 'figure', name })
    at = m.index + m[0].length
  }
  blocks.push({ kind: 'html', html: marked.parse(body.slice(at), { async: false }) })
  const sections = [...body.matchAll(/^## (.+)$/gm)].map((m) => ({ id: slug(m[1]), title: m[1] }))
  return {
    title,
    byline: byline.split(' · ').slice(0, 2),
    blocks: blocks.filter((b) => b.kind === 'figure' || b.html.trim()),
    sections,
    minutes: Math.round(body.split(/\s+/).length / WORDS_PER_MINUTE),
  }
}
