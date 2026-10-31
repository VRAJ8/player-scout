// "The transfer test": does a player's style survive a change of club?
// scout/travel.py builds the index on each season alone and ranks a
// player's new profile against everyone in his role the season before. The
// curve is how often his old self is among his k closest, for players who
// stayed at their club and players who moved, against chance; then which
// traits go with him, and three real transfers. Numbers from travel.json.
// The write-up (pages/Writeup.tsx) shows the same curve, traits and
// transfers beside the text.
import { motion, useReducedMotion } from 'motion/react'
import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { Link } from 'react-router'
import { useTravel, type Travel as Doc, type TravelExample } from '../../data/travel'
import type { BundleMeta, Engine } from '../../engine/engine'
import { ordinal, ROLE_NAMES, seasonName } from '../../format'
import { EASE } from '../ease'
import { Counter, Reveal } from '../fx'

// Margins in px. The chart is drawn at its real width, so text stays 12px on a phone.
const L = 44, R = 64, T = 16, B = 46
const X_TICKS = [1, 2, 5, 10, 20, 50]
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1]
const SERIES = [
  { key: 'stayer', label: 'stayed' },
  { key: 'mover', label: 'moved' },
  { key: 'chance', label: 'chance' },
] as const

const percent = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`
const plural = (role: string) => `${(ROLE_NAMES[role] ?? role).toLowerCase()}s`

export function Travel({ meta, engine }: { meta: BundleMeta | null; engine: Engine | null }) {
  const doc = useTravel()
  if (!doc) return null
  const { n, curve } = doc
  const chance1 = curve.chance[0]
  const times = Math.round(curve.mover[0] / chance1)
  return (
    <section className="travel wrap" aria-labelledby="travel-title">
      <header className="travel-head">
        <Reveal><p className="eyebrow">The transfer test</p></Reveal>
        <Reveal delay={0.05}><h2 id="travel-title" className="travel-title">Does style travel?</h2></Reveal>
        <Reveal delay={0.1}>
          <p className="muted">
            A similarity engine could just be measuring the team around a player. So the index is built on one
            season and on the next, separately, and every player in both is asked: does his new profile pick out
            his old one, among everyone in his role? {n.stayer.toLocaleString()} players stayed at their club.{' '}
            {n.mover.toLocaleString()} changed it.
          </p>
        </Reveal>
      </header>

      <div className="travel-facts">
        <Fact className="stayer" value={Math.round(curve.stayer[0] * 100)} unit="%" delay={0}>
          of players who stayed find their old self first, out of ~{doc.pool} in their role
        </Fact>
        <Fact className="mover" value={Math.round(curve.mover[0] * 100)} unit="%" delay={0.06}>
          of players who moved still do: {times}× chance ({percent(chance1, 1)})
        </Fact>
        <Fact value={doc.median_rank.stayer} to={doc.median_rank.mover} delay={0.12}>
          where the old self ranks, at the median: stayed, then moved
        </Fact>
        <Fact value={doc.league.same.median_rank} to={doc.league.other.median_rank} delay={0.18}>
          moved within a league, then to another one: a new league costs more
        </Fact>
      </div>

      <div className="travel-grid">
        <Reveal className="panel travel-chart"><Curve doc={doc} /></Reveal>
        <Reveal delay={0.08} className="panel travel-traits"><Traits doc={doc} meta={meta} /></Reveal>
      </div>

      <Examples doc={doc} engine={engine} />

      <Reveal>
        <p className="travel-note faint small">
          {doc.transitions.map((t) => t.split(' -> ').map(seasonName).join(' → ')).join(' and ')}: each
          player’s last 15 matches of each season, ranked against that season’s players, and compared within the
          role he played in both. Players who changed club during a window are left out. The engine mostly
          measures the player, and partly his team.{' '}
          <Link to="/player-or-team" className="travel-link">The full write-up: player or team? →</Link>
        </p>
      </Reveal>
    </section>
  )
}

function Fact({ value, to, unit, className = '', delay, children }: {
  value: number; to?: number; unit?: string; className?: string; delay: number; children: ReactNode
}) {
  return (
    <Reveal delay={delay} className={`travel-fact ${className}`}>
      <p className="travel-fact-value num">
        <Counter value={value} />{unit}
        {to !== undefined && <><span className="travel-arrow" aria-hidden="true"> → </span><span className="sr-only"> then </span><Counter value={to} /></>}
      </p>
      <p className="muted small">{children}</p>
    </Reveal>
  )
}

/** Share of players whose old self is among their k closest, k on a log axis. */
export function Curve({ doc }: { doc: Doc }) {
  const reduced = useReducedMotion()
  const kMax = doc.curve.stayer.length
  const [k, setK] = useState(1)
  const figure = useRef<HTMLElement>(null)
  const [size, setSize] = useState({ w: 640, h: 420 })
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.max(280, Math.round(entry.contentRect.width))
      setSize({ w, h: Math.round(Math.min(420, Math.max(260, w * 0.62))) })
    })
    ro.observe(figure.current!)
    return () => ro.disconnect()
  }, [])
  const { w: W, h: H } = size
  const IW = W - L - R, IH = H - T - B
  const x = (kk: number) => L + (Math.log(kk) / Math.log(kMax)) * IW
  const y = (v: number) => T + (1 - v) * IH
  const paths = useMemo(() => {
    const iw = size.w - L - R, ih = size.h - T - B
    return Object.fromEntries(SERIES.map(({ key }) => [key, doc.curve[key].map((v, i, all) =>
      `${i ? 'L' : 'M'}${(L + (Math.log(i + 1) / Math.log(all.length)) * iw).toFixed(1)},${(T + (1 - v) * ih).toFixed(1)}`,
    ).join('')]))
  }, [doc, size])

  function pick(e: PointerEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect()
    const f = Math.min(1, Math.max(0, (e.clientX - box.left - L) / IW))
    setK(Math.min(kMax, Math.max(1, Math.round(Math.exp(f * Math.log(kMax))))))
  }

  const at = (key: (typeof SERIES)[number]['key']) => doc.curve[key][k - 1]
  return (
    <figure className="travel-figure" ref={figure}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width={W}
        height={H}
        role="img"
        aria-label={`Old self among his closest ${k}: ${percent(at('stayer'))} of players who stayed, ${percent(at('mover'))} of players who moved, ${percent(at('chance'), 1)} by chance.`}
        onPointerMove={pick}
        onPointerDown={pick}
      >
        {Y_TICKS.map((v) => (
          <g key={v} className="travel-axis">
            <line x1={L} x2={L + IW} y1={y(v)} y2={y(v)} />
            <text x={L - 8} y={y(v)} textAnchor="end" dominantBaseline="middle">{percent(v)}</text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={t} className="travel-axis" x={x(t)} y={T + IH + 18} textAnchor="middle">{t}</text>
        ))}
        <text className="travel-axis-title" x={L + IW / 2} y={H - 4} textAnchor="middle">
          old self among his closest k (of ~{doc.pool})
        </text>
        <line className="travel-guide" x1={x(k)} x2={x(k)} y1={T} y2={T + IH} />
        {SERIES.map(({ key, label }, i) => {
          const last = doc.curve[key][kMax - 1]
          return (
            <g key={key}>
              {/* pathLength draws with stroke-dasharray, which would undo the
                  chance line's dashes: that one fades in instead */}
              <motion.path
                className={`travel-line ${key}`}
                d={paths[key]}
                initial={key === 'chance' ? { opacity: reduced ? 1 : 0 } : { pathLength: reduced ? 1 : 0 }}
                whileInView={key === 'chance' ? { opacity: 1 } : { pathLength: 1 }}
                viewport={{ once: true, margin: '-15% 0px' }}
                transition={{ duration: 1.6, ease: EASE, delay: 0.2 + i * 0.25 }}
              />
              <text className={`travel-end ${key}`} x={x(kMax) + 8} y={y(last)} dominantBaseline="middle">{label}</text>
              <circle className={`travel-dot ${key}`} cx={x(k)} cy={y(at(key))} r={key === 'chance' ? 3 : 5} />
            </g>
          )
        })}
      </svg>
      <figcaption className="travel-readout" aria-live="polite">
        <span>Old self among his closest <b className="num">{k}</b>:</span>
        <span><b className="stayer num">{percent(at('stayer'))}</b> stayed</span>
        <span><b className="mover num">{percent(at('mover'))}</b> moved</span>
        <span><b className="num">{percent(at('chance'), 1)}</b> chance</span>
      </figcaption>
      <label className="travel-k">
        <span className="sr-only">How many closest players</span>
        <input type="range" min={1} max={kMax} value={k} onChange={(e) => setK(Number(e.target.value))} />
      </label>
    </figure>
  )
}

/** Per trait group: how well this season's percentile predicts next season's. */
export function Traits({ doc, meta }: { doc: Doc; meta: BundleMeta | null }) {
  const reduced = useReducedMotion()
  const labels = useMemo(() => {
    const out: Record<string, string> = {}
    for (const f of meta?.features ?? []) out[f.bucket] = f.bucket_label
    return out
  }, [meta])
  const name = (b: string) => labels[b] ?? b.replace('_', ' ')
  const rows = doc.traits
  const most = rows[0], least = rows[rows.length - 1]
  return (
    <>
      <h3>What goes with him, and what stays at the club</h3>
      <p className="muted small">
        How well a player’s percentile in each trait predicts the next season’s (rank correlation; 1 would be
        perfect), for players who <span className="travel-key stayer">stayed</span> and players who{' '}
        <span className="travel-key mover">moved</span>. The bigger the drop, the more the trait belongs to the
        team: {name(most.bucket).toLowerCase()} most of all, {name(least.bucket).toLowerCase()} least.
      </p>
      <ul className="trait-rows">
        {rows.map((r, i) => {
          const lo = Math.min(r.stayer, r.mover), hi = Math.max(r.stayer, r.mover)
          return (
            <li key={r.bucket} className="trait-row">
              <span className="trait-name">{name(r.bucket)}</span>
              <span className="trait-track" aria-hidden="true">
                <motion.span
                  className="trait-gap"
                  style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }}
                  initial={{ opacity: reduced ? 0.6 : 0 }}
                  whileInView={{ opacity: 0.6 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.6, delay: 0.5 + i * 0.05 }}
                />
                <span className="trait-dot stayer" style={{ left: `${r.stayer * 100}%` }} />
                <motion.span
                  className="trait-dot mover"
                  initial={{ left: `${(reduced ? r.mover : r.stayer) * 100}%` }}
                  whileInView={{ left: `${r.mover * 100}%` }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.9, ease: EASE, delay: 0.3 + i * 0.05 }}
                />
              </span>
              <span className="trait-vals num">
                <span className="stayer">{r.stayer.toFixed(2)}</span> → <span className="mover">{r.mover.toFixed(2)}</span>
              </span>
            </li>
          )
        })}
      </ul>
    </>
  )
}

/** Three transfers picked by rule: still himself, pulled to his new club, changed the most. */
export function Examples({ doc, engine }: { doc: Doc; engine: Engine | null }) {
  return (
    <ol className="travel-cases">
      {doc.examples.map((e, i) => (
        <Reveal as="li" key={e.kind} delay={i * 0.08} className="panel travel-case">
          <Example e={e} engine={engine} />
        </Reveal>
      ))}
    </ol>
  )
}

const KIND = { still: 'Still himself', pulled: 'Became his new club', changed: 'Changed the most' } as const

function Example({ e, engine }: { e: TravelExample; engine: Engine | null }) {
  const [early, late] = e.seasons.split(' -> ')
  const pool = `${e.pool} ${plural(e.role)}`
  const now = engine?.players.get(e.player_id)
  return (
    <>
      <span className="travel-kind">{KIND[e.kind]}</span>
      <h3>{e.player}</h3>
      <p className="travel-move">{e.from} → {e.to} <span className="faint">· {seasonName(early)} → {seasonName(late)}</span></p>
      <p className="muted small">
        {e.kind === 'still' && <>His {seasonName(late)} profile picks out his {seasonName(early)} self first, of {pool}.</>}
        {e.kind === 'pulled' && <>His old self ranks {ordinal(e.rank)} of {pool}. His closest match now is {e.closest}’s {seasonName(early)}, at {e.closest_team} before he arrived.</>}
        {e.kind === 'changed' && <>Of the most-played movers, the furthest from his old self: {ordinal(e.rank)} of {pool}.</>}
      </p>
      {now && <Link className="travel-link" to={`/player/${e.player_id}`}>His style now →</Link>}
    </>
  )
}
