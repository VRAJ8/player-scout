import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { FOCUSES } from '../data/focus'
import { profile, useEngine, type Bucket } from '../data/hooks'
import { useValue, type ValueState } from '../data/values'
import type { Engine, Filters as F, Hit, PlayerRec, SearchResult } from '../engine/engine'
import { dash, league, num, ordinal, ROLE_NAMES, signed } from '../format'
import { Bar, Counter } from './fx'
import { HonourMark } from './Honour'
import { EASE } from './ease'
import { PlayerHeatmap } from './viz/Heatmap'
import { Radar, type RadarSeries } from './viz/Radar'

export function Tiles({ p }: { p: PlayerRec }) {
  return (
    <div className="tiles">
      <div className="tile">
        <span className="tile-label">npxG / 90</span>
        <span className="tile-value">{p.npxg90 == null ? dash : <Counter value={p.npxg90} decimals={2} />}</span>
        <span className="tile-detail">non-penalty expected goals</span>
      </div>
      <div className="tile">
        <span className="tile-label">Open-play xA / 90</span>
        <span className="tile-value">{p.xa90 == null ? dash : <Counter value={p.xa90} decimals={2} />}</span>
        <span className="tile-detail">expected assists</span>
      </div>
      <div className="tile">
        <span className="tile-label">Set pieces</span>
        <span className="tile-value">{p.sp_ch100 == null ? dash : <Counter value={p.sp_ch100} decimals={1} />}</span>
        <span className="tile-detail">
          {p.sp_pct != null ? `chances per 100 deliveries · ${ordinal(p.sp_pct)} pct` : `${num(p.sp_90, 1)} deliveries / 90 · not rated`}
        </span>
      </div>
    </div>
  )
}

export function Profile({ p }: { p: PlayerRec }) {
  const engine = useEngine()
  const [open, setOpen] = useState<string | null>(null)
  if (!engine) return null
  const buckets: Bucket[] = profile(engine, p)
  return (
    <ul className="profile">
      {buckets.map((b, i) => (
        <li key={b.bucket}>
          <button className="profile-row" aria-expanded={open === b.bucket} onClick={() => setOpen(open === b.bucket ? null : b.bucket)}>
            <span className="profile-label">{b.label}</span>
            <Bar value={b.pct} delay={0.15 + i * 0.05} />
            <span className="profile-num num">{Math.round(b.pct * 100)}</span>
          </button>
          <AnimatePresence initial={false}>
            {open === b.bucket && (
              <motion.ul
                className="profile-features"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.4, ease: EASE }}
              >
                {b.features.map((f, j) => (
                  <li key={f.key} className="profile-row sub">
                    <span className="profile-label">{f.label}</span>
                    <Bar value={f.pct} delay={j * 0.04} />
                    <span className="profile-num num">{Math.round(f.pct * 100)}</span>
                  </li>
                ))}
              </motion.ul>
            )}
          </AnimatePresence>
        </li>
      ))}
    </ul>
  )
}

/** His trait groups as a radar; with `b`, the comparison drawn over it. */
export function StyleRadar({ a, b }: { a: PlayerRec; b?: PlayerRec }) {
  const engine = useEngine()
  if (!engine) return null
  const pa = profile(engine, a)
  const series: RadarSeries[] = [{ name: a.player, values: pa.map((x) => x.pct), tone: 'a' }]
  if (b) series.push({ name: b.player, values: profile(engine, b).map((x) => x.pct), tone: 'b' })
  return (
    <figure className="radar-figure">
      <Radar axes={pa.map((x) => x.label)} series={series} />
      <figcaption className="radar-key small faint">
        {b && <><span className="swatch a" /> {a.player} <span className="swatch b" /> {b.player} · </>}
        dashed ring: the {a.role === b?.role || !b ? a.role : 'role'} median
      </figcaption>
    </figure>
  )
}

export type Timeframe = 'form' | 'season'
export type FilterState = Required<Pick<F, 'maxAge' | 'setPieces' | 'level' | 'focus'>> & { n: number; tf: Timeframe }

export function Filters({ value, onChange }: { value: FilterState; onChange: (f: FilterState) => void }) {
  const set = (patch: Partial<FilterState>) => onChange({ ...value, ...patch })
  return (
    <div className="filters" role="group" aria-label="Filters">
      <div className="segmented" role="group" aria-label="Timeframe"
        title="Form: his last 15 matches, how he plays now. Season: his last 38, steadier through a dip in form.">
        {([['form', 'Form', 'last 15'], ['season', 'Season', 'last 38']] as const).map(([key, label, sub]) => (
          <button key={key} type="button" aria-pressed={value.tf === key} className={value.tf === key ? 'on' : ''}
            onClick={() => set({ tf: key })}>
            {label} <span className="faint">· {sub}</span>
          </button>
        ))}
      </div>
      <label className={`filter ${value.focus ? 'focused' : ''}`}
        title="The brief: count one trait group three times over -- another Trent for his passing, another Kane for his goals.">
        <span>Focus</span>
        <select value={value.focus ?? ''} onChange={(e) => set({ focus: e.target.value || null })}>
          <option value="">Overall</option>
          {FOCUSES.map((f) => <option key={f.key} value={f.key}>{f.label}</option>)}
        </select>
      </label>
      <label className="filter">
        <span>Show</span>
        <select value={value.n} onChange={(e) => set({ n: Number(e.target.value) })}>
          {[10, 15, 20, 30].map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
      </label>
      <label className="filter">
        <span>Max age</span>
        <select value={value.maxAge ?? ''} onChange={(e) => set({ maxAge: e.target.value ? Number(e.target.value) : null })}>
          <option value="">Any</option>
          {[21, 23, 25, 28, 30].map((a) => <option key={a} value={a}>{a}</option>)}
        </select>
      </label>
      <Toggle label="Set-piece takers" on={value.setPieces != null} onToggle={(on) => set({ setPieces: on ? 70 : null })}
        hint="Of his 30 closest, those whose chances per delivery rank at or above this percentile among takers.">
        <select aria-label="Set-piece percentile" value={value.setPieces ?? 70} disabled={value.setPieces == null}
          onChange={(e) => set({ setPieces: Number(e.target.value) })}>
          {[50, 70, 80, 90].map((p) => <option key={p} value={p}>{p}th pct+</option>)}
        </select>
      </Toggle>
      <Toggle label="At his level" on={value.level != null} onToggle={(on) => set({ level: on ? 80 : null })}
        hint="Of his 30 closest, those producing at least this share of his npxG + open-play xA per 90.">
        <select aria-label="Share of his output" value={value.level ?? 80} disabled={value.level == null}
          onChange={(e) => set({ level: Number(e.target.value) })}>
          {[60, 80, 100, 120].map((p) => <option key={p} value={p}>{p}%+</option>)}
        </select>
      </Toggle>
    </div>
  )
}

function Toggle(props: { label: string; hint: string; on: boolean; onToggle: (on: boolean) => void; children: React.ReactNode }) {
  return (
    <div className={`filter toggle ${props.on ? 'on' : ''}`} title={props.hint}>
      <label>
        <input type="checkbox" checked={props.on} onChange={(e) => props.onToggle(e.target.checked)} />
        <span className="switch" aria-hidden="true"><motion.span layout transition={{ duration: 0.3, ease: EASE }} /></span>
        <span>{props.label}</span>
      </label>
      {props.children}
    </div>
  )
}

export function Results({ data, roles, selected, onCompare, focus, window = 15 }: {
  data: SearchResult; roles: string[]; selected: number | null; onCompare: (h: Hit) => void
  focus?: string | null; window?: number
}) {
  // the focus applies to the whole search; the other filters to his 30 closest
  const poolFilters = focus ? data.filters.slice(1) : data.filters
  const filtered = poolFilters.length > 0
  const focusLabel = FOCUSES.find((f) => f.key === focus)?.label
  return (
    <section className="panel results" aria-label="Similar players">
      <header>
        <h2>Plays most like {data.player.player}</h2>
        <p className="muted small">
          Style over the last {window} matches, within his role{focusLabel ? `, focused on ${focusLabel.toLowerCase()} (it counts 3x)` : ''}.
          {filtered && ` Of his 30 closest: ${poolFilters.join(' and ')}.`}
        </p>
        {roles.length > 1 && (
          <p className="muted small">
            He plays {roles.join(' and ')}: the list mixes matches from each by his starts, and each similarity is on
            its own role’s scale.
          </p>
        )}
      </header>

      {data.emptyReason ? (
        <motion.p className="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>{data.emptyReason}</motion.p>
      ) : (
        <ol className="result-list">
          <AnimatePresence initial mode="popLayout">
            {data.results.map((r, i) => (
              <motion.li
                key={r.player_id}
                layout
                initial={{ opacity: 0, x: 24 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -24, transition: { duration: 0.2 } }}
                transition={{ duration: 0.55, ease: EASE, delay: Math.min(i, 12) * 0.035 }}
                className={`result ${r.player_id === selected ? 'selected' : ''}`}
              >
                <button className="result-main" onClick={() => onCompare(r)} aria-label={`Compare with ${r.player}`}>
                  <span className="result-rank num">{filtered ? r.rank : i + 1}</span>
                  <span className="result-who">
                    <span className="result-name">{r.player}<HonourMark id={r.player_id} /></span>
                    <span className="result-meta">
                      {r.team} · {league(r.league)} · {r.age ?? dash}
                      <span className={`tag ${r.as !== r.role ? 'cross' : ''}`}>{r.as !== r.role ? `${r.role} as ${r.as}` : r.role}</span>
                    </span>
                  </span>
                  <span className="result-sim">
                    <Bar value={Math.max(0, r.similarity)} delay={0.1 + Math.min(i, 12) * 0.035} />
                    <span className="num">{r.similarity.toFixed(2)}</span>
                  </span>
                  <span className="result-stats num">
                    <span title="npxG per 90">{num(r.npxg90)}</span>
                    <span title="open-play xA per 90">{num(r.xa90)}</span>
                    <span title="set-piece chances per 100 deliveries">{r.sp_ch100 == null ? dash : num(r.sp_ch100, 1)}</span>
                  </span>
                </button>
                <Link className="result-scout" to={`/player/${r.player_id}`} title={`Players like ${r.player}`}>Scout →</Link>
              </motion.li>
            ))}
          </AnimatePresence>
        </ol>
      )}
      {!data.emptyReason && (
        <p className="result-key faint small">Columns: similarity · npxG / 90 · open-play xA / 90 · set-piece chances per 100 deliveries</p>
      )}
      {data.notes.map((n) => <p key={n} className="note">Note: {n}</p>)}
    </section>
  )
}

export function CompareDrawer({ a, b, onClose, engine: given }: {
  a: PlayerRec; b: PlayerRec; onClose: () => void; engine?: Engine
}) {
  const fallback = useEngine()!
  const engine = given ?? fallback
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    ref.current?.focus()
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  const feats = engine.compare(a.player_id, b.player_id)
  const sim = engine.similarity(a.player_id, b.player_id)
  const value = [useValue(a.player_id), useValue(b.player_id)] as const
  const byGap = feats.filter((f) => f.gap != null).sort((x, y) => x.gap! - y.gap!)
  const groups = feats.reduce<Record<string, typeof feats>>((acc, f) => ((acc[f.bucket_label] ??= []).push(f), acc), {})

  return (
    <motion.div className="drawer-backdrop" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <motion.aside
        className="drawer" role="dialog" aria-modal="true" aria-label={`${a.player} compared with ${b.player}`}
        tabIndex={-1} ref={ref} onClick={(e) => e.stopPropagation()} data-lenis-prevent
        initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }} transition={{ duration: 0.6, ease: EASE }}
      >
        <button className="close" onClick={onClose} aria-label="Close comparison">×</button>
        <header className="compare-head">
          {[a, b].map((p, i) => (
            <div key={p.player_id} className="who">
              <span className={`swatch ${i ? 'b' : 'a'}`} />
              <strong>{p.player}</strong>
              <span className="muted small">{p.team} · {league(p.league)} · {ROLE_NAMES[p.role] ?? p.role}</span>
              {i === 1 && <Link className="chip small" to={`/player/${p.player_id}`}>Scout {p.player.split(' ').at(-1)} →</Link>}
            </div>
          ))}
        </header>
        <div className="compare-summary">
          <Stat label="Similarity" value={sim ? sim.similarity.toFixed(2) : dash} detail={sim ? `style, compared as ${sim.role}` : 'no role in common'} />
          <Stat label="npxG / 90" value={`${num(a.npxg90)} · ${num(b.npxg90)}`} />
          <Stat label="xA / 90" value={`${num(a.xa90)} · ${num(b.xa90)}`} />
          <Stat label="Set pieces" value={`${num(a.sp_ch100, 1)} · ${num(b.sp_ch100, 1)}`} detail="chances per 100 deliveries" />
        </div>
        {a.role !== b.role && <p className="note">Different roles: each is ranked against his own ({a.role} vs {b.role}).</p>}
        <CompareValue a={value[0]} b={value[1]} />
        <h3 className="section-title">Style shape <span className="small">trait groups, percentile within role</span></h3>
        <StyleRadar a={a} b={b} />
        <h3 className="section-title">On the pitch <span className="small">touches, last 15 matches each</span></h3>
        <div className="compare-heat">
          <PlayerHeatmap id={a.player_id} name={a.player} />
          <PlayerHeatmap id={b.player_id} name={b.player} tone="b" />
        </div>
        <div className="compare-lists">
          <FeatureList title="Most alike" items={byGap.slice(0, 6)} />
          <FeatureList title="Biggest differences" items={byGap.slice(-6).reverse()} />
        </div>
        <h3 className="section-title">Every trait <span className="small">percentile within role</span></h3>
        {Object.entries(groups).map(([g, fs]) => (
          <div key={g} className="compare-bucket">
            <h4>{g}</h4>
            {fs.map((f) => <Pair key={f.key} label={f.label} a={f.pct_a} b={f.pct_b} />)}
          </div>
        ))}
      </motion.aside>
    </motion.div>
  )
}

function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value small-value">{value}</span>
      {detail && <span className="tile-detail">{detail}</span>}
    </div>
  )
}

/** On-ball value side by side: each a percentile within his own role over his
 * last 38 matches, then per 90. A player below the season floors has none. */
function CompareValue({ a, b }: { a: ValueState; b: ValueState }) {
  if (a.status === 'loading' || a.status === 'off' || b.status === 'loading' || b.status === 'off') return null
  const va = a.status === 'ready' ? a.value : null
  const vb = b.status === 'ready' ? b.value : null
  if (!va && !vb) return null
  return (
    <>
      <h3 className="section-title">On-ball value <span className="small">percentile within role, last {a.window} matches</span></h3>
      <Pair label="Value added" a={va && va.pct / 100} b={vb && vb.pct / 100} />
      <p className="compare-value-note muted small">
        {va ? signed(va.per90) : dash} and {vb ? signed(vb.per90) : dash} per 90: what his actions on the ball add
        to his team’s chance of scoring, net of the ball he gives away.
        {(!va || !vb) && ` A dash: under 900 minutes or 10 starts in his last ${a.window} matches.`}
      </p>
    </>
  )
}

function FeatureList({ title, items }: { title: string; items: { key: string; label: string; pct_a: number | null; pct_b: number | null }[] }) {
  return (
    <div>
      <h3 className="section-title">{title}</h3>
      {items.map((f) => <Pair key={f.key} label={f.label} a={f.pct_a} b={f.pct_b} />)}
    </div>
  )
}

function Pair({ label, a, b }: { label: string; a: number | null; b: number | null }) {
  // Missing is a dash, never 0.
  const pa = a == null ? dash : Math.round(a * 100), pb = b == null ? dash : Math.round(b * 100)
  return (
    <div className="pair">
      <span className="pair-label">{label}</span>
      <span className="pair-bars"><Bar value={a ?? 0} tone="a" /><Bar value={b ?? 0} tone="b" /></span>
      <span className="pair-nums num" aria-hidden="true">{pa}<br />{pb}</span>
      <span className="sr-only">{pa} vs {pb}</span>
    </div>
  )
}
