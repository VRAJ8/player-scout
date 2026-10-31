// The write-up, "Player or team?": docs/player-or-team.md rendered on the
// site (data/writeup.ts), with the transfer test's live charts where the text
// marks them, and a contents list that follows the reader.
import { useLenis } from 'lenis/react'
import { motion } from 'motion/react'
import { useEffect, useState, type MouseEvent } from 'react'
import source from '../../../docs/player-or-team.md?raw'
import { EASE } from '../components/ease'
import { Reveal, SplitWords } from '../components/fx'
import { Page } from '../components/shell'
import { Curve, Examples, Traits } from '../components/story/Travel'
import { useTitle } from '../components/title'
import { useData, useEngine } from '../data/hooks'
import { useTravel } from '../data/travel'
import { parse, REPO, type Figure as FigureName } from '../data/writeup'

const doc = parse(source)

export default function Writeup() {
  useTitle('Player or team?')
  const lenis = useLenis()
  const active = useActiveSection(doc.sections.map((s) => s.id))

  function go(e: MouseEvent<HTMLAnchorElement>, id: string) {
    const el = document.getElementById(id)
    if (!el) return
    e.preventDefault()
    // Both honour the heading's scroll-margin-top, which keeps it below the nav.
    if (lenis) lenis.scrollTo(el)
    else el.scrollIntoView({ behavior: 'smooth' })
    history.replaceState(null, '', `#${id}`)
  }

  // A link to a section (#where-the-team-lives) lands on it once the page is drawn.
  useEffect(() => {
    const id = decodeURIComponent(location.hash.slice(1))
    const el = id && document.getElementById(id)
    if (!el) return
    const t = setTimeout(() => (lenis ? lenis.scrollTo(el, { immediate: true }) : el.scrollIntoView()), 50)
    return () => clearTimeout(t)
  }, [lenis])

  return (
    <Page className="writeup-page">
      <article className="wrap writeup">
        <header className="writeup-hero">
          <motion.p className="eyebrow" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.6 }}>
            Write-up
          </motion.p>
          <h1 className="writeup-title"><SplitWords text={doc.title} stagger={0.04} /></h1>
          <motion.p className="writeup-byline" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4, duration: 0.7, ease: EASE }}>
            {doc.byline.join(' · ')} · {doc.minutes} min read ·{' '}
            <a href={`${REPO}docs/player-or-team.md`} target="_blank" rel="noreferrer">on GitHub ↗</a>
          </motion.p>
        </header>

        <div className="writeup-layout">
          <nav className="writeup-toc" aria-label="Contents">
            <p className="writeup-toc-title">Contents</p>
            <ol>
              {doc.sections.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} className={active === s.id ? 'active' : ''} aria-current={active === s.id ? 'location' : undefined}
                    onClick={(e) => go(e, s.id)}>{s.title}</a>
                </li>
              ))}
            </ol>
          </nav>
          <div className="prose">
            {doc.blocks.map((b, i) => b.kind === 'html'
              // Our own markdown, from the repository: safe to set as HTML.
              ? <div key={i} dangerouslySetInnerHTML={{ __html: b.html }} />
              : <Figure key={i} name={b.name} />)}
          </div>
        </div>
      </article>
    </Page>
  )
}

/** One of the transfer test's charts, from the site's own data (travel.json). */
function Figure({ name }: { name: FigureName }) {
  const travel = useTravel()
  const data = useData()
  const engine = useEngine()
  if (!travel) return null
  const note = 'Live from the site’s data: each player’s last 15 matches of each season, both changes of season pooled.'
  return (
    <Reveal className={`writeup-figure figure-${name}`}>
      {name === 'curve' && (
        <div className="panel">
          <Curve doc={travel} />
          <p className="faint small writeup-figure-note">Move across the chart, or drag the slider. {note}</p>
        </div>
      )}
      {name === 'traits' && (
        <div className="panel travel-traits">
          <Traits doc={travel} meta={data.meta} />
          <p className="faint small writeup-figure-note">{note}</p>
        </div>
      )}
      {name === 'examples' && <Examples doc={travel} engine={engine} />}
    </Reveal>
  )
}

/** The section heading the reader is in: the last one above the upper third of the screen. */
function useActiveSection(ids: string[]): string | null {
  const [active, setActive] = useState<string | null>(null)
  useEffect(() => {
    const on = () => {
      let current: string | null = null
      for (const id of ids) {
        const el = document.getElementById(id)
        if (el && el.getBoundingClientRect().top < window.innerHeight / 3) current = id
      }
      setActive(current)
    }
    on()
    window.addEventListener('scroll', on, { passive: true })
    return () => window.removeEventListener('scroll', on)
  }, [ids.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  return active
}
