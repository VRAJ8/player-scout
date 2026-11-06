// "Under the hood": the pipeline from raw events to the engine in your
// browser. A rail fills as the page scrolls and each stage lights up when the
// line reaches it; under reduced motion everything is simply lit.
import { useLenis } from 'lenis/react'
import { useLayoutEffect, useRef } from 'react'
import type { BundleMeta } from '../../engine/engine'
import { gsap, ScrollTrigger } from './scroll'

type Stage = { title: string; body: string; tech: string[]; pair?: { title: string; body: string; tech: string[] } }

function stages(meta: BundleMeta | null): Stage[] {
  const matches = meta ? meta.matches.toLocaleString() : 'every'
  const players = meta ? meta.players.toLocaleString() : 'every'
  return [
    {
      title: 'WhoScored event data',
      body: `Every pass, tackle, take-on and aerial, with where it happened: ${matches} matches over two seasons, scraped headless with ad networks blocked and a watchdog for hung pages.`,
      tech: ['soccerdata', 'Selenium'],
      pair: {
        title: 'Our own xG',
        body: 'Every shot valued from where it was taken, how, and the pass that set it up, by a model trained on other seasons’ shots. The passer gets the xA.',
        tech: ['scikit-learn'],
      },
    },
    {
      title: 'Per-match counts',
      body: 'Each player’s events in each match, counted from coordinates: progressive passes, entries into the box, touches by third, open-play chances.',
      tech: ['Python', 'pandas'],
    },
    {
      title: 'The last 15 matches',
      body: 'Counts summed across the window and divided by minutes once. Success rates shrunk toward his role, by amounts measured from split-half reliability.',
      tech: ['pandas', 'NumPy'],
    },
    {
      title: 'The quality gate',
      body: 'Fails loudly, not quietly: on empty features, one value for everyone, an unmapped position, or xG coverage under 95%.',
      tech: ['Python'],
    },
    {
      title: 'Within-role percentiles',
      body: 'Every number ranked against his role, centred at zero, and weighted so each of the nine trait groups counts the same.',
      tech: ['pandas'],
    },
    {
      title: 'Nearest neighbours',
      body: `Cosine similarity, one index per role, ${players} players. Hybrids sit in every role they start 30% of their games in.`,
      tech: ['NumPy', 'scikit-learn'],
    },
    {
      title: 'A static export',
      body: 'Derived numbers only: style vectors, percentiles, touch maps and the style map. No events, no server, no open API.',
      tech: ['JSON', 'Vercel'],
    },
    {
      title: 'Your browser',
      body: 'A TypeScript port of the search runs right here, and answers exactly as Python does: 9,260 real answers checked identical.',
      tech: ['React', 'TypeScript', 'Vite', 'Motion', 'GSAP', 'Lenis', 'd3'],
    },
  ]
}

export function Pipeline({ meta }: { meta: BundleMeta | null }) {
  const list = useRef<HTMLDivElement>(null)
  useLenis(() => ScrollTrigger.update())

  useLayoutEffect(() => {
    const el = list.current!
    const mm = gsap.matchMedia()
    mm.add('(prefers-reduced-motion: no-preference)', () => {
      el.classList.add('animated')
      gsap.fromTo(el.querySelector('.pipe-fill'), { scaleY: 0 }, {
        scaleY: 1, ease: 'none',
        scrollTrigger: { trigger: el, start: 'top 70%', end: 'bottom 70%', scrub: 0.4 },
      })
      el.querySelectorAll('.pipe-stage').forEach((stage) => {
        ScrollTrigger.create({ trigger: stage, start: 'top 70%', toggleClass: 'lit' })
      })
      return () => el.classList.remove('animated')
    })
    return () => mm.revert()
  }, [])

  return (
    <section className="pipe wrap" aria-labelledby="pipe-title">
      <header className="pipe-head">
        <p className="eyebrow">Under the hood</p>
        <h2 id="pipe-title" className="pipe-title">From a pass in Madrid to a line on your screen.</h2>
        <p className="muted">
          Tests run in CI on every pull request: pytest for the pipeline, and vitest to check the browser
          engine against Python. Every bug fixed so far has a test that fails if it comes back.
        </p>
      </header>
      <div className="pipe-list" ref={list}>
        <span className="pipe-rail" aria-hidden="true"><span className="pipe-fill" /></span>
        <ol className="pipe-stages">
        {stages(meta).map((s, i) => (
          <li key={s.title} className="pipe-stage">
            <span className="pipe-dot" aria-hidden="true" />
            <div className={`pipe-cards ${s.pair ? 'two' : ''}`}>
              {[s, ...(s.pair ? [s.pair] : [])].map((c) => (
                <div key={c.title} className="pipe-card panel">
                  <span className="pipe-n">{String(i + 1).padStart(2, '0')}</span>
                  <h3>{c.title}</h3>
                  <p className="muted">{c.body}</p>
                  <p className="pipe-tech">{c.tech.map((t) => <span key={t} className="tag">{t}</span>)}</p>
                </div>
              ))}
            </div>
          </li>
        ))}
        </ol>
      </div>
    </section>
  )
}
