import { useCallback, useEffect, useState } from 'react'
import { api, type Comparison, type Meta, type Profile, type SearchFilters, type Similar } from './api'
import { Compare } from './components/Compare'
import { Filters } from './components/Filters'
import { PlayerPanel } from './components/PlayerPanel'
import { Results } from './components/Results'
import { SearchBox } from './components/SearchBox'
import { date } from './format'

// Everything a view depends on lives in the URL, so back/forward and
// bookmarks work: ?player=ID&vs=ID&n=10&age=23&sp=70&level=80
type View = { player: number | null; vs: number | null; filters: SearchFilters }

const DEFAULT_FILTERS: SearchFilters = { n: 10, maxAge: null, setPieces: null, level: null }
const EXAMPLES = ['Declan Rice', 'Harry Kane', 'Lamine Yamal', 'Virgil van Dijk', 'Bruno Fernandes']

function int(v: string | null): number | null {
  const n = v === null ? NaN : Number(v)
  return Number.isInteger(n) ? n : null
}

function readUrl(): View {
  const q = new URLSearchParams(location.search)
  return {
    player: int(q.get('player')),
    vs: int(q.get('vs')),
    filters: {
      n: int(q.get('n')) ?? DEFAULT_FILTERS.n,
      maxAge: int(q.get('age')),
      setPieces: int(q.get('sp')),
      level: int(q.get('level')),
    },
  }
}

function writeUrl(v: View, push: boolean) {
  const q = new URLSearchParams()
  if (v.player !== null) q.set('player', String(v.player))
  if (v.vs !== null) q.set('vs', String(v.vs))
  if (v.filters.n !== DEFAULT_FILTERS.n) q.set('n', String(v.filters.n))
  if (v.filters.maxAge !== null) q.set('age', String(v.filters.maxAge))
  if (v.filters.setPieces !== null) q.set('sp', String(v.filters.setPieces))
  if (v.filters.level !== null) q.set('level', String(v.filters.level))
  const url = q.size ? `?${q}` : location.pathname
  if (push) history.pushState(null, '', url)
  else history.replaceState(null, '', url)
}

export default function App() {
  const [view, setView] = useState<View>(readUrl)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [similar, setSimilar] = useState<Similar | null>(null)
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Keyed by the pair it belongs to, so a new comparison never shows an old error.
  const [compareError, setCompareError] = useState<{ key: string; message: string } | null>(null)

  const go = useCallback((patch: Partial<View>, push = true) => {
    setView((v) => {
      const next = { ...v, ...patch }
      writeUrl(next, push)
      return next
    })
  }, [])

  useEffect(() => {
    const onPop = () => setView(readUrl())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  useEffect(() => {
    api.meta().then(setMeta).catch((e: Error) => setError(e.message))
  }, [])

  // Each effect ignores its response if the view moved on before it arrived.
  useEffect(() => {
    if (view.player === null) return
    let live = true
    api.profile(view.player)
      .then((p) => live && setProfile(p))
      .catch((e: Error) => live && setError(e.message))
    return () => { live = false }
  }, [view.player])

  useEffect(() => {
    if (view.player === null) return
    let live = true
    api.similar(view.player, view.filters)
      .then((s) => { if (live) { setSimilar(s); setError(null) } })
      .catch((e: Error) => live && setError(e.message))
    return () => { live = false }
  }, [view.player, view.filters])

  useEffect(() => {
    if (view.player === null || view.vs === null) return
    let live = true
    const key = `${view.player}-${view.vs}`
    api.compare(view.player, view.vs)
      .then((c) => live && setComparison(c))
      .catch((e: Error) => live && setCompareError({ key, message: e.message }))
    return () => { live = false }
  }, [view.player, view.vs])

  const closeCompare = useCallback(() => go({ vs: null }), [go])

  async function pickExample(name: string) {
    try {
      const [hit] = await api.players(name)
      if (hit) go({ player: hit.player_id, vs: null })
    } catch (e) {
      setError((e as Error).message)
    }
  }

  // Only show responses for the player in view: switching players must not
  // briefly pair the new name with the old results.
  const sim = similar?.player.player_id === view.player ? similar : null
  const prof = profile?.player.player_id === view.player ? profile : null
  const current = prof?.player ?? sim?.player ?? null
  const cmp = comparison?.a.player_id === view.player && comparison?.b.player_id === view.vs
    ? comparison : null
  const cmpError = compareError?.key === `${view.player}-${view.vs}` ? compareError.message : null

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/" onClick={(e) => { e.preventDefault(); go({ player: null, vs: null }) }}>
          <span className="brand-mark" aria-hidden="true" />
          Player Scout
        </a>
        <SearchBox onPick={(p) => go({ player: p.player_id, vs: null })} autoFocus={view.player === null} />
        {meta && (
          <p className="freshness muted small">
            {meta.players.toLocaleString()} players · {meta.leagues.length} leagues · to {date(meta.latest_match)}
          </p>
        )}
      </header>

      {error && <p className="error banner">{error}</p>}

      {view.player === null ? (
        <main className="intro">
          <h1>Who plays like him?</h1>
          <p className="muted">
            Pick a player and get the footballers across Europe’s top five leagues whose style is closest
            to his over their last {meta?.window ?? 15} matches — built from every pass, tackle and take-on,
            with xG and xA from Understat. Then narrow to set-piece takers or players at his output level.
          </p>
          <div className="examples">
            {EXAMPLES.map((n) => <button key={n} className="chip" onClick={() => pickExample(n)}>{n}</button>)}
          </div>
        </main>
      ) : (
        <main className="layout">
          {current && (
            <PlayerPanel player={current} roles={prof?.roles ?? sim?.roles ?? [current.role]}
                         profile={prof?.profile ?? null} />
          )}
          <div className="stack">
            <Filters value={view.filters} onChange={(f) => go({ filters: f }, false)} />
            {sim ? (
              <Results
                data={sim}
                selected={view.vs}
                onCompare={(r) => go({ vs: r.player_id })}
                onScout={(r) => go({ player: r.player_id, vs: null })}
              />
            ) : (
              !error && <p className="muted">Loading…</p>
            )}
          </div>
        </main>
      )}

      <footer className="credits muted small">
        Event data: WhoScored (Opta) · xG and xA: Understat · an independent, non-commercial project
      </footer>

      {view.player !== null && view.vs !== null && (
        <Compare
          data={cmp}
          error={cmpError}
          onClose={closeCompare}
          onScout={(id) => go({ player: id, vs: null })}
        />
      )}
    </div>
  )
}
