import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router'
import { SplitWords } from '../components/fx'
import { Board, Result } from '../components/game/Board'
import { Dossier } from '../components/game/Dossier'
import { SearchBox } from '../components/SearchBox'
import { Page } from '../components/shell'
import { useTitle } from '../components/title'
import { ROLE_COLORS } from '../components/universe/roles'
import { UniverseCanvas, type Camera, type HoverInfo, type Insets, type Mark } from '../components/universe/UniverseCanvas'
import { useMedia } from '../components/useMedia'
import { useData, useEngine } from '../data/hooks'
import type { Engine } from '../engine/engine'
import { league, ROLE_NAMES } from '../format'
import { useSeasonEngine } from '../data/season'
import { BAND_COLORS, cluesOpen, fileNumber, MAX_GUESSES, roleGaps, scorer, targetOf } from '../game/daily'
import { load, save, streak, type Saved } from '../game/store'

const SIDE = 440 // the file's width on wide screens
const BOARD = 340 // the board's, when it has a column of its own
const GUTTER = 48
const NO_ROLES = new Set<string>()

export default function Daily() {
  const data = useData()
  const form = useEngine()
  const season = useSeasonEngine(true)
  const [params] = useSearchParams()
  useTitle('Blind Scout')
  const [today] = useState(() => fileNumber(Date.now())) // a page left open keeps its file
  const asked = /^\d+$/.test(params.get('n') ?? '') ? Number(params.get('n')) : today
  const n = asked >= 1 && asked < today ? asked : today // an old file, or today's

  if (data.status === 'error') return <Page><div className="wrap"><p className="error">{data.error}</p></div></Page>
  if (season.status === 'error') return <Page><div className="wrap"><p className="error">The season view didn’t load. Reload to try again.</p></div></Page>
  // The clues and the guesses are on the season view; the touch map and the
  // map's positions come from the 15-match index, so he needs to be in both.
  const engine = season.status === 'ready' ? season.engine : null
  const target = engine && form ? targetOf(n, (id) => engine.players.has(id) && form.players.has(id)) : null
  return (
    <Page className="daily">
      {engine && form && target != null
        ? <Game key={n} engine={engine} form={form} n={n} today={today} target={target} />
        : <Header n={n} />}
    </Page>
  )
}

function Header({ n }: { n: number }) {
  return (
    <header className="daily-head">
      <p className="eyebrow">Daily · File No. {n}</p>
      <h1 className="daily-title"><SplitWords text="Blind Scout" /></h1>
      <p className="daily-lede">
        A scouting file with the name blacked out. Eight guesses, and every wrong one unseals more of the file.
      </p>
    </header>
  )
}

function Game({ engine, form, n, today, target }: { engine: Engine; form: Engine; n: number; today: number; target: number }) {
  const wide = useMedia('(min-width: 1000px)') // the map fills the page, with the file over it
  const roomy = useMedia('(min-width: 1360px)') // and the board gets its own column
  const [saved, setSaved] = useState<Saved>(load)
  const [candidate, setCandidate] = useState<number | null>(null)
  const [note, setNote] = useState('')
  const [hover, setHover] = useState<HoverInfo | null>(null)
  const [camera, setCamera] = useState<Camera | null>(null)
  const nonce = useRef(0)

  // The season view has no map of its own: its players sit where the universe puts them.
  const players = useMemo(
    () => [...engine.players.values()].map((p) => ({ ...p, xy: form.players.get(p.player_id)?.xy })),
    [engine, form],
  )
  const score = useMemo(() => scorer(engine, target, roleGaps(players)), [engine, target, players])
  const ids = useMemo(() => saved[n]?.ids ?? [], [saved, n])
  const guesses = useMemo(() => ids.filter((id) => engine.players.has(id)).map(score), [ids, engine, score])
  const won = ids.includes(target)
  const done = won || ids.length >= MAX_GUESSES
  const wrong = useMemo(() => guesses.filter((g) => g.id !== target).map((g) => g.id), [guesses, target])
  const player = engine.player(target)

  const marks = useMemo<Mark[]>(() => {
    const out = guesses.filter((g) => g.id !== target).map((g) => ({ id: g.id, color: BAND_COLORS[g.band] }))
    return candidate != null ? [...out, { id: candidate, color: '#edf5f1' }] : out
  }, [guesses, candidate, target])

  // The end: the map flies to the hidden player, with lines out to every guess.
  useEffect(() => {
    if (done) setCamera({ kind: 'fly', id: target, nonce: ++nonce.current })
  }, [done, target])

  function guess(id: number) {
    setCandidate(null)
    if (done) return
    if (ids.includes(id)) {
      setNote(`${engine.player(id).player} is already on the board.`)
      return
    }
    setNote('')
    const next = [...ids, id]
    const entry = id === target || next.length >= MAX_GUESSES ? { ids: next, won: id === target } : { ids: next }
    const all = { ...saved, [n]: entry }
    setSaved(all)
    save(all)
  }

  const fit: Insets = wide
    ? { top: 76, right: roomy ? BOARD + GUTTER + 16 : 24, bottom: 36, left: SIDE + GUTTER + 16 }
    : { top: 12, right: 12, bottom: 12, left: 12 }
  const last = guesses.at(-1)
  const picked = candidate != null ? engine.player(candidate) : null

  const board = (
    <>
      {done && <Result player={player} n={n} today={today} guesses={guesses} won={won} streak={streak(saved, today)} canShare={!wide} />}
      {(roomy || guesses.length > 0) && (
        <h2 className="section-title daily-board-title">
          The board <span className="small">{guesses.length} of {MAX_GUESSES}</span>
        </h2>
      )}
      <Board engine={engine} guesses={guesses} slots={roomy && !done} />
    </>
  )
  const rule = (
    <p className="faint small daily-rule">
      Heat is the engine’s ranking within a role, over the last 38 matches. It can’t compare across roles, so a guess
      from another role only hears how far apart the two roles are, and tops out at warm.
    </p>
  )

  return (
    <>
      <div className="daily-map" id="daily-map">
        <UniverseCanvas
          players={players}
          hidden={NO_ROLES}
          selected={done ? target : null}
          matches={done ? wrong : []}
          camera={camera}
          fit={fit}
          focus={fit}
          marks={marks}
          still={!wide}
          onSelect={(id) => {
            if (done) return
            if (id != null && ids.includes(id)) setNote(`${engine.player(id).player} is already on the board.`)
            else { setNote(''); setCandidate(id) }
          }}
          onHover={setHover}
        />
        {picked && (
          <div className="daily-pick" style={{ left: fit.left, right: fit.right }}>
            <div className="daily-pick-card">
              <span className="daily-pick-name"><strong>{picked.player}</strong><span className="muted small">{picked.team}</span></span>
              <button className="btn" onClick={() => guess(picked.player_id)}>Name this player</button>
              <button className="daily-pick-x" aria-label="Cancel" onClick={() => setCandidate(null)}>×</button>
            </div>
          </div>
        )}
        <p className="daily-credit" style={{ left: wide ? fit.left : 14 }}>Event data: WhoScored (Opta) · xG and xA: our own model · {players.length.toLocaleString()} players</p>
      </div>

      <aside className="daily-side panel" data-lenis-prevent aria-label="The scouting file">
        <Header n={n} />
        {!done && (
          <div className="daily-guess">
            <SearchBox compact autoFocus={wide} index={engine} placeholder="Name a player" onPick={(p) => guess(p.player_id)} />
            <p className="faint small daily-hint">
              {note || `${MAX_GUESSES - ids.length} guesses left. Type a name, or ${wide ? 'click a dot on the map' : 'tap a dot on the map below'}.`}
            </p>
          </div>
        )}
        <p className="sr-only" aria-live="polite">{last ? `${engine.player(last.id).player}: ${last.verdict}` : ''}</p>
        {!roomy && board}
        <Dossier engine={engine} player={player} open={cluesOpen(wrong.length, done)} reveal={done} />
        {!roomy && rule}
      </aside>

      {roomy && <aside className="daily-board panel" data-lenis-prevent aria-label="The board">{board}{rule}</aside>}

      {hover && (
        <div
          className="uni-tip"
          style={{ left: hover.x, top: hover.y, translate: hover.x > window.innerWidth - 280 ? 'calc(-100% - 16px) 16px' : '16px 16px' }}
        >
          <strong>{hover.p.player}</strong>
          <span>{hover.p.team} · {league(hover.p.league)}</span>
          <span style={{ color: ROLE_COLORS[hover.p.role] }}>{ROLE_NAMES[hover.p.role] ?? hover.p.role}</span>
        </div>
      )}
    </>
  )
}
