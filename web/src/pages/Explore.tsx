import { motion } from 'motion/react'
import { useMemo } from 'react'
import { Link } from 'react-router'
import { Bar, Reveal, SplitWords } from '../components/fx'
import { EASE } from '../components/ease'
import { SearchBox } from '../components/SearchBox'
import { Page } from '../components/shell'
import { findPlayers, useEngine } from '../data/hooks'
import { useTitle } from '../components/title'
import { league, ROLE_NAMES } from '../format'

const FEATURED = ['Lamine Yamal', 'Declan Rice', 'Harry Kane', 'Pedri', 'Virgil van Dijk', 'Bruno Fernandes',
  'Michael Olise', 'Alphonso Davies', 'Rodri']

export default function Explore() {
  const engine = useEngine()
  useTitle('Explore')
  const cards = useMemo(() => {
    if (!engine) return []
    return FEATURED.flatMap((name) => {
      const [p] = findPlayers(engine, name, 1)
      return p ? [{ p, top: engine.find(p.player_id, 3) }] : []
    })
  }, [engine])

  return (
    <Page>
      <div className="wrap explore">
        <header className="explore-head">
          <p className="eyebrow">Explore</p>
          <h1 className="page-title"><SplitWords text="Find a player’s closest styles." /></h1>
          <motion.div className="explore-search" initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.4, duration: 0.8, ease: EASE }}>
            <SearchBox autoFocus />
          </motion.div>
        </header>

        <Reveal><h2 className="section-title">Start with one of these</h2></Reveal>
        <div className="cards">
          {cards.map(({ p, top }, i) => (
            <Reveal key={p.player_id} delay={(i % 3) * 0.08} className="card-wrap">
              <Link to={`/player/${p.player_id}`} className="card panel">
                <div className="card-head">
                  <div>
                    <h3>{p.player}</h3>
                    <p className="muted small">{p.team} · {league(p.league)}</p>
                  </div>
                  <span className="tag">{ROLE_NAMES[p.role] ?? p.role}</span>
                </div>
                <p className="card-sub faint small">Plays most like</p>
                <ul className="card-list">
                  {top.map((h, j) => (
                    <li key={h.player_id}>
                      <span className="card-name">{h.player}</span>
                      <Bar value={h.similarity} delay={0.2 + j * 0.1} />
                      <span className="num small muted">{h.similarity.toFixed(2)}</span>
                    </li>
                  ))}
                </ul>
                <span className="card-cta">See all →</span>
              </Link>
            </Reveal>
          ))}
          {!engine && Array.from({ length: 6 }, (_, i) => <div key={i} className="card panel skeleton" />)}
        </div>
      </div>
    </Page>
  )
}
