import { AnimatePresence, motion } from 'motion/react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { Link, useSearchParams } from 'react-router'
import { EASE } from '../components/ease'
import { Bar, SplitWords } from '../components/fx'
import { SearchBox } from '../components/SearchBox'
import { Page } from '../components/shell'
import { useTitle } from '../components/title'
import { ROLE_COLORS, ROLE_ORDER, ROLE_PLURAL } from '../components/universe/roles'
import { UniverseCanvas, type Camera, type HoverInfo, type Insets } from '../components/universe/UniverseCanvas'
import { useData, useEngine } from '../data/hooks'
import { league, ROLE_NAMES } from '../format'

const int = (v: string | null) => (v != null && /^\d+$/.test(v) ? Number(v) : null)
const PANEL = 440 // side panel width plus its gaps, on wide screens

type Move = { kind: 'fly'; id: number } | { kind: 'zoom'; by: number } | { kind: 'reset' }

export default function Universe() {
  const engine = useEngine()
  const data = useData()
  const [params, setParams] = useSearchParams()
  const selected = int(params.get('p'))
  const player = engine && selected != null ? engine.players.get(selected) ?? null : null
  const [hidden, setHidden] = useState<Set<string>>(() => new Set())
  const [hover, setHover] = useState<HoverInfo | null>(null)
  // A link to /universe?p=ID opens flown to that player.
  const [camera, setCamera] = useState<Camera | null>(() => (selected != null ? { kind: 'fly', id: selected, nonce: 0 } : null))
  const nonce = useRef(0)
  const wide = useMedia('(min-width: 900px)') // side panel rather than bottom sheet
  const side = useMedia('(min-width: 1100px)') // header in a column beside the map
  const headRef = useRef<HTMLDivElement>(null)
  const legendRef = useRef<HTMLDivElement>(null)
  const panelRef = useRef<HTMLElement>(null)
  const [fit, setFit] = useState<Insets>({ top: 80, right: 24, bottom: 60, left: 24 })
  // The map waits for the first measurement: mounted with the placeholder
  // insets, a deep link's camera aimed at dots that then moved.
  const [measured, setMeasured] = useState(false)

  // Rest the map in the space the overlays leave free. Layout offsets, not
  // bounding rects, so entry animations don't count; and a selection only
  // hides overlays (visibility), so the map never shifts under the camera.
  useLayoutEffect(() => {
    const head = headRef.current!, legend = legendRef.current!
    const stage = head.offsetParent as HTMLElement
    const measure = () => {
      const W = stage.clientWidth, H = stage.clientHeight
      const next = W >= 1100
        ? { top: 76, right: 80, bottom: 40, left: head.offsetLeft + head.offsetWidth + 24 }
        : { top: head.offsetTop + head.offsetHeight + 12, right: 16, bottom: H - legend.offsetTop + 12, left: 16 }
      setFit((prev) => (Object.keys(next) as (keyof Insets)[]).every((k) => prev[k] === next[k]) ? prev : next)
      setMeasured(true)
    }
    measure()
    // fonts landing, the legend rewrapping, the window resizing
    const ro = new ResizeObserver(measure)
    for (const el of [stage, head, legend]) ro.observe(el)
    return () => ro.disconnect()
  }, [])
  useTitle(player ? `${player.player} in the universe` : 'Universe')

  const players = useMemo(() => (engine ? [...engine.players.values()] : []), [engine])
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const p of players) c[p.role] = (c[p.role] ?? 0) + 1
    return c
  }, [players])
  const hits = useMemo(() => (engine && player ? engine.find(player.player_id, 10) : []), [engine, player])
  const matchIds = useMemo(() => hits.map((h) => h.player_id), [hits])

  const move = useCallback((m: Move) => setCamera({ ...m, nonce: ++nonce.current }), [])
  const choose = useCallback((id: number | null) => {
    setParams((prev) => {
      const next = new URLSearchParams(prev)
      if (id == null) next.delete('p')
      else next.set('p', String(id))
      return next
    }, { replace: true, preventScrollReset: true })
    if (id != null) move({ kind: 'fly', id })
  }, [setParams, move])

  // a new selection starts at the top of its list
  useEffect(() => { panelRef.current?.scrollTo({ top: 0 }) }, [selected])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') choose(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [choose])

  const toggle = (role: string) => setHidden((prev) => {
    const next = new Set(prev)
    if (next.has(role)) next.delete(role)
    else next.add(role)
    return next
  })

  const focus: Insets = !player ? fit
    : wide ? { ...fit, right: PANEL }
    : { top: 64, right: 12, left: 12, bottom: window.innerHeight * 0.5 } // header hides; sheet below

  if (data.status === 'error') return <Page><div className="wrap"><p className="error">{data.error}</p></div></Page>

  return (
    <Page className={`universe ${player ? 'has-sel' : ''}`}>
      <div className="uni-scrim" aria-hidden="true" />
      {engine && measured && (
        <UniverseCanvas
          players={players}
          hidden={hidden}
          selected={player?.player_id ?? null}
          matches={matchIds}
          camera={camera}
          fit={fit}
          focus={focus}
          onSelect={choose}
          onHover={setHover}
        />
      )}

      <div className="uni-head" ref={headRef}>
        <p className="eyebrow">Universe</p>
        <h1 className="uni-title"><SplitWords text="Every player, one map." /></h1>
        <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5, duration: 0.8, ease: EASE }}>
          <p className="uni-lede">
            {players.length ? `${players.length.toLocaleString()} players` : 'Every player'} from Europe’s top five
            leagues, placed by how they play. The closer two dots, the more alike their style.
          </p>
          <p className="uni-hint">
            <span className="uni-hint-short">Closer dots play more alike · </span>Scroll or pinch to zoom · drag to pan · click a dot
          </p>
          <div className="uni-search">
            <SearchBox compact placeholder="Find a player on the map" onPick={(p) => choose(p.player_id)} />
          </div>
        </motion.div>
      </div>

      <motion.div
        ref={legendRef}
        className="uni-legend" role="group" aria-label="Show or hide roles"
        initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.9, duration: 0.8, ease: EASE }}
      >
        {ROLE_ORDER.map((r) => (
          <button key={r} className={`uni-role ${hidden.has(r) ? 'off' : ''}`} aria-pressed={!hidden.has(r)} onClick={() => toggle(r)}>
            <span className="uni-dot" style={{ background: ROLE_COLORS[r] }} />
            {ROLE_PLURAL[r]}
            <span className="faint num">{counts[r] ?? 0}</span>
          </button>
        ))}
      </motion.div>

      <div className={`uni-controls ${player && wide ? 'shift' : ''}`}>
        <button aria-label="Zoom in" onClick={() => move({ kind: 'zoom', by: 1.6 })}>+</button>
        <button aria-label="Zoom out" onClick={() => move({ kind: 'zoom', by: 1 / 1.6 })}>−</button>
        <button aria-label="Show the whole map" onClick={() => move({ kind: 'reset' })}>⤢</button>
      </div>

      <div className="uni-axis" aria-hidden="true" style={side ? { left: (fit.left + window.innerWidth - fit.right) / 2 } : undefined}>
        <span>More attacking</span><span className="uni-axis-line" /><span>More defensive</span>
      </div>
      <p className="uni-credit">Event data: WhoScored (Opta) · xG and xA: our own model</p>

      <AnimatePresence>
        {player && (
          <motion.aside
            key="panel"
            ref={panelRef}
            className="uni-panel panel"
            aria-label={`Players most like ${player.player}`}
            data-lenis-prevent
            initial={wide ? { opacity: 0, x: 40 } : { opacity: 0, y: 40 }}
            animate={{ opacity: 1, x: 0, y: 0 }}
            exit={wide ? { opacity: 0, x: 40 } : { opacity: 0, y: 40 }}
            transition={{ duration: 0.5, ease: EASE }}
          >
            <button className="close" aria-label="Close" onClick={() => choose(null)}>×</button>
            <AnimatePresence mode="wait" initial={false}>
              <motion.div
                key={player.player_id}
                initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.3, ease: EASE }}
              >
                <p className="eyebrow" style={{ color: ROLE_COLORS[player.role] }}>
                  {ROLE_NAMES[player.role] ?? player.role}
                  {player.roles.length > 1 && <span className="uni-also"> · also {player.roles.slice(1).join(', ')}</span>}
                </p>
                <h2 className="uni-name">{player.player}</h2>
                <p className="muted small">
                  {player.team} · {league(player.league)}{player.age != null && ` · ${player.age}`}
                </p>
                <h3 className="section-title">Plays most like</h3>
                {player.roles.length > 1 && (
                  <p className="faint small uni-note">
                    He plays {player.roles.join(' and ')}: matches from each by his starts, each similarity on its own role’s scale.
                  </p>
                )}
                <ol className="uni-list">
                  {hits.map((h, i) => (
                    <li key={h.player_id}>
                      <button onClick={() => choose(h.player_id)}>
                        <span className="uni-rank num">{i + 1}</span>
                        <span className="uni-dot" style={{ background: ROLE_COLORS[h.role] }} />
                        <span className="uni-who">
                          <span className="uni-hit">{h.player}</span>
                          <span className="uni-sub">
                            {h.team}
                            {player.roles.length > 1 && (
                              <span className={`tag ${h.as !== h.role ? 'cross' : ''}`}>{h.as !== h.role ? `${h.role} as ${h.as}` : h.role}</span>
                            )}
                          </span>
                        </span>
                        <Bar value={h.similarity} delay={0.1 + i * 0.04} />
                        <span className="num small muted">{h.similarity.toFixed(2)}</span>
                      </button>
                    </li>
                  ))}
                </ol>
                <Link to={`/player/${player.player_id}`} className="btn uni-cta">Full scouting report →</Link>
              </motion.div>
            </AnimatePresence>
          </motion.aside>
        )}
      </AnimatePresence>

      {hover && (
        <div
          className="uni-tip"
          style={{ left: hover.x, top: hover.y, translate: hover.x > window.innerWidth - 280 ? 'calc(-100% - 16px) 16px' : '16px 16px' }}
        >
          <strong>{hover.p.player}</strong>
          <span>{hover.p.team} · {league(hover.p.league)}</span>
          <span style={{ color: ROLE_COLORS[hover.p.role] }}>
            {ROLE_NAMES[hover.p.role] ?? hover.p.role}{hover.p.roles.length > 1 && ` / ${hover.p.roles.slice(1).join(', ')}`}
            {hover.p.age != null && <span className="muted"> · {hover.p.age}</span>}
          </span>
        </div>
      )}
    </Page>
  )
}

function useMedia(query: string) {
  return useSyncExternalStore(
    (cb) => {
      const m = window.matchMedia(query)
      m.addEventListener('change', cb)
      return () => m.removeEventListener('change', cb)
    },
    () => window.matchMedia(query).matches,
  )
}
