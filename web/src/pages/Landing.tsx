import { motion, useScroll, useTransform } from 'motion/react'
import { useRef } from 'react'
import { Link, useNavigate } from 'react-router'
import { Counter, Pitch, Reveal, SplitWords } from '../components/fx'
import { EASE } from '../components/ease'
import { SearchBox } from '../components/SearchBox'
import { Page } from '../components/shell'
import { findPlayers, useData, useEngine } from '../data/hooks'
import { useTitle } from '../components/title'

const EXAMPLES = ['Declan Rice', 'Harry Kane', 'Lamine Yamal', 'Virgil van Dijk', 'Bruno Fernandes', 'Pedri']

const STEPS = [
  { n: '01', title: 'Every event', body: 'Each pass, tackle, take-on and shot of the last 15 matches, with where on the pitch it happened — plus the xG of every chance.' },
  { n: '02', title: 'A style, in 36 numbers', body: 'Per-90 rates and ratios in nine trait groups, ranked against players in the same role, small samples shrunk toward the average.' },
  { n: '03', title: 'Who plays like him', body: 'The closest styles in Europe’s top five leagues — then narrow to set-piece takers, or players at his output level.' },
]

export default function Landing() {
  const data = useData()
  const engine = useEngine()
  const navigate = useNavigate()
  const hero = useRef<HTMLDivElement>(null)
  const { scrollYProgress } = useScroll({ target: hero, offset: ['start start', 'end start'] })
  const pitchY = useTransform(scrollYProgress, [0, 1], ['0%', '30%'])
  const pitchScale = useTransform(scrollYProgress, [0, 1], [1, 1.15])
  const fade = useTransform(scrollYProgress, [0, 0.8], [1, 0])
  const meta = data.meta
  useTitle(null)

  function example(name: string) {
    if (!engine) return
    const [p] = findPlayers(engine, name, 1)
    if (p) navigate(`/player/${p.player_id}`)
  }

  return (
    <Page className="landing">
      <section className="hero" ref={hero}>
        <motion.div className="hero-pitch" style={{ y: pitchY, scale: pitchScale }}>
          <Pitch delay={0.3} />
        </motion.div>
        <motion.div className="hero-inner wrap" style={{ opacity: fade }}>
          <motion.p className="eyebrow" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.2, duration: 0.8 }}>
            Scouting by playing style · Europe’s top five leagues
          </motion.p>
          <h1 className="hero-title">
            <SplitWords text="Who plays" delay={0.25} />
            <br />
            <SplitWords text="like him?" delay={0.45} className="accent-text" />
          </h1>
          <motion.p
            className="hero-lede"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.9, duration: 0.9, ease: EASE }}
          >
            Name a player. Get the footballers whose style is closest to his — built from every pass,
            tackle, take-on and shot of their last 15 matches.
          </motion.p>
          <motion.div
            className="hero-search"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 1.1, duration: 0.9, ease: EASE }}
          >
            <SearchBox />
            <div className="examples">
              {EXAMPLES.map((n, i) => (
                <motion.button
                  key={n}
                  className="chip"
                  onClick={() => example(n)}
                  disabled={!engine}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 1.3 + i * 0.06, duration: 0.6, ease: EASE }}
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.96 }}
                >
                  {n}
                </motion.button>
              ))}
            </div>
          </motion.div>
        </motion.div>
        <motion.div className="scroll-cue" aria-hidden="true" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 2.2 }}>
          <span />
        </motion.div>
      </section>

      <section className="wrap stats">
        {[
          { v: meta?.players ?? 0, label: 'players, compared on their last 15 matches' },
          { v: meta?.matches ?? 0, label: 'matches of events, two seasons' },
          { v: meta?.leagues.length ?? 5, label: 'leagues' },
          { v: meta?.features.length ?? 36, label: 'style features per player' },
        ].map((s, i) => (
          <Reveal key={s.label} delay={i * 0.08} className="stat">
            <span className="stat-value"><Counter value={s.v} /></span>
            <span className="stat-label">{s.label}</span>
          </Reveal>
        ))}
      </section>

      <section className="wrap steps">
        <Reveal><p className="eyebrow">How it works</p></Reveal>
        <Reveal delay={0.05}><h2 className="steps-title">From raw events to “who plays like him”.</h2></Reveal>
        <div className="steps-grid">
          {STEPS.map((s, i) => (
            <Reveal key={s.n} delay={0.1 + i * 0.1} className="panel step">
              <span className="step-n">{s.n}</span>
              <h3>{s.title}</h3>
              <p className="muted">{s.body}</p>
            </Reveal>
          ))}
        </div>
        <Reveal delay={0.2} className="steps-cta">
          <Link to="/explore" className="btn">Start exploring →</Link>
        </Reveal>
      </section>
    </Page>
  )
}
