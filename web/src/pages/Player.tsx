import { AnimatePresence, motion } from 'motion/react'
import { useCallback, useMemo } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'
import { Reveal, SplitWords } from '../components/fx'
import { EASE } from '../components/ease'
import { CompareDrawer, Filters, Profile, Results, StyleRadar, Tiles, type FilterState } from '../components/player'
import { FOCUSES } from '../data/focus'
import { SearchBox } from '../components/SearchBox'
import { SeasonBySeason } from '../components/Seasons'
import { ScoutingReport } from '../components/Report'
import { OnBallValue } from '../components/Value'
import { HonourBadge } from '../components/Honour'
import { Page } from '../components/shell'
import { useData, useEngine } from '../data/hooks'
import { useSeasonEngine } from '../data/season'
import { useTitle } from '../components/title'
import { PlayerHeatmap } from '../components/viz/Heatmap'
import { NeighbourWeb } from '../components/viz/NeighbourWeb'
import { league, ROLE_NAMES } from '../format'

const int = (v: string | null) => (v != null && /^\d+$/.test(v) ? Number(v) : null)

export default function Player() {
  const { id } = useParams()
  const [params, setParams] = useSearchParams()
  const engine = useEngine()
  const data = useData()
  const playerId = int(id ?? null)
  const focusParam = params.get('focus')
  const filters: FilterState = {
    n: int(params.get('n')) ?? 10,
    maxAge: int(params.get('age')),
    setPieces: int(params.get('sp')),
    level: int(params.get('level')),
    focus: FOCUSES.some((f) => f.key === focusParam) ? focusParam : null,
    tf: params.get('tf') === 'season' ? 'season' : 'form',
  }
  const vs = int(params.get('vs'))

  const setFilters = (f: FilterState) => {
    const next = new URLSearchParams(params)
    const put = (k: string, v: number | null, dflt?: number) =>
      v == null || v === dflt ? next.delete(k) : next.set(k, String(v))
    put('n', f.n, 10); put('age', f.maxAge); put('sp', f.setPieces); put('level', f.level)
    if (f.focus) next.set('focus', f.focus); else next.delete('focus')
    if (f.tf === 'season') next.set('tf', 'season'); else next.delete('tf')
    setParams(next, { replace: true, preventScrollReset: true })
  }
  const setVs = useCallback((v: number | null) => {
    setParams((prev) => {
      const next = new URLSearchParams(prev)
      if (v == null) next.delete('vs')
      else next.set('vs', String(v))
      return next
    }, { preventScrollReset: true })
  }, [setParams])

  // The season view: its own engine, fetched the first time it's asked for.
  const season = useSeasonEngine(filters.tf === 'season')
  const inSeason = season.status === 'ready' && playerId != null && season.engine.players.has(playerId)
  const active = filters.tf === 'season' && inSeason && season.status === 'ready' ? season.engine : engine
  const window = active === engine ? 15 : 38
  const formPlayer = engine && playerId != null ? engine.players.get(playerId) ?? null : null
  const player = active && playerId != null ? active.players.get(playerId) ?? formPlayer : null
  const result = useMemo(
    () => (active && player ? active.search(player.player_id, filters.n, filters) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [active, player, filters.n, filters.maxAge, filters.setPieces, filters.level, filters.focus],
  )
  const other = active && vs != null ? active.players.get(vs) ?? null : null
  const seasonNote = filters.tf !== 'season' ? null
    : season.status === 'loading' ? 'Loading the season view…'
    : season.status === 'error' ? 'The season view didn’t load; showing form.'
    : !inSeason ? 'Not enough of his last 38 matches for a season view (900+ minutes and 10+ starts); showing form.'
    : null
  useTitle(player ? (other ? `${player.player} vs ${other.player}` : `Players like ${player.player}`) : null)

  if (data.status === 'error') return <Page><div className="wrap"><p className="error">{data.error}</p></div></Page>
  if (!engine) return <Page><div className="wrap player-skeleton"><div className="skeleton title" /><div className="skeleton block" /></div></Page>
  if (!player || !result) {
    return (
      <Page>
        <div className="wrap narrow">
          <h1 className="page-title">No such player in the index.</h1>
          <p className="muted">He may have played too few minutes or starts in his last 15 matches.</p>
          <div className="explore-search"><SearchBox /></div>
        </div>
      </Page>
    )
  }

  return (
    <Page>
      <div className="wrap">
        <header className="player-hero" key={player.player_id}>
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.6 }} className="crumbs small">
            <Link to="/explore" className="muted">Explore</Link> <span className="faint">/</span> <span className="muted">{ROLE_NAMES[player.role] ?? player.role}s</span>
          </motion.div>
          <HonourBadge id={player.player_id} />
          <h1 className="player-name"><SplitWords text={player.player} stagger={0.05} /></h1>
          <motion.p className="player-meta" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.35, duration: 0.7, ease: EASE }}>
            {player.team} · {league(player.league)} · {ROLE_NAMES[player.role] ?? player.role}
            {player.roles.length > 1 && <span className="also"> · also {player.roles.slice(1).join(', ')}</span>}
            {player.age != null && ` · ${player.age}`}
            <span className="faint"> · {player.minutes?.toLocaleString()} min in his last {player.matches_in_window} matches{active !== engine ? ' (season view)' : ''}</span>
          </motion.p>
          <div className="player-search"><SearchBox compact placeholder="Scout someone else" /></div>
        </header>

        <ScoutingReport id={player.player_id} key={`r${player.player_id}`} />

        <div className="player-grid">
          <aside className="player-side">
            <Reveal className="panel">
              <Tiles p={player} />
              <OnBallValue id={player.player_id} key={`v${player.player_id}`} />
              <h3 className="section-title">Style shape <span className="small">percentile within {player.role}, last {window} matches</span></h3>
              <StyleRadar a={player} key={player.player_id} />
              <h3 className="section-title">Trait by trait <span className="small">open a group for its parts</span></h3>
              <Profile p={player} key={`p${player.player_id}`} />
            </Reveal>
          </aside>
          <div className="player-main">
            <Reveal delay={0.05}><Filters value={filters} onChange={setFilters} /></Reveal>
            <Reveal delay={0.1}>
              {seasonNote && <p className="note season-note" role="status">{seasonNote}</p>}
              <Results data={result} roles={player.roles} selected={vs} onCompare={(h) => setVs(h.player_id)}
                focus={filters.focus} window={window} />
            </Reveal>
          </div>
        </div>

        <section className="player-viz" aria-label="Visuals">
          <Reveal className="panel viz-panel">
            <header className="viz-head">
              <p className="eyebrow">On the pitch</p>
              <h2 className="viz-title">Where he plays</h2>
              <p className="muted small">
                Every touch in his last 15 matches{active === engine ? ', the same ones his style is built from' : ' (the season view’s list is built on his last 38)'}. He attacks to the right.
              </p>
            </header>
            <PlayerHeatmap id={player.player_id} name={player.player} key={player.player_id} />
          </Reveal>
          <Reveal className="panel viz-panel" delay={0.08}>
            <header className="viz-head">
              <p className="eyebrow">Neighbourhood</p>
              <h2 className="viz-title">Who sits around him</h2>
              <p className="muted small">
                His list as a web: nearer means more alike. A thread joins two matches in each other’s top ten.{' '}
                <Link to={`/universe?p=${player.player_id}`} className="viz-link">See them on the map →</Link>
              </p>
            </header>
            {active && result.results.length > 0
              ? <NeighbourWeb engine={active} player={player} hits={result.results} />
              : <p className="muted small">{result.emptyReason ?? 'No matches to draw.'}</p>}
          </Reveal>
        </section>

        <Reveal className="panel seasons-panel">
          <header className="viz-head">
            <p className="eyebrow">Over time</p>
            <h2 className="viz-title">Season by season</h2>
          </header>
          <SeasonBySeason engine={engine} player={player} key={player.player_id} />
        </Reveal>
      </div>
      <AnimatePresence>
        {other && active && <CompareDrawer key={other.player_id} a={player} b={other} engine={active} onClose={() => setVs(null)} />}
      </AnimatePresence>
    </Page>
  )
}
