// "How it works", told through one real player: his touches pile up on a
// pitch, become his heatmap, then 36 numbers, then a shape ranked within his
// role, then his closest matches. A sticky stage changes scene as the text
// steps scroll past (ScrollTrigger); the first scene is scrubbed, dots
// arriving with the scroll. Every figure is his, from the live data.
import { useLenis } from 'lenis/react'
import { AnimatePresence, motion, useMotionValue, useMotionValueEvent, useReducedMotion, type MotionValue } from 'motion/react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router'
import { profile } from '../../data/hooks'
import { useTouchMap, type TouchMap } from '../../data/touches'
import type { Engine, Hit, PlayerRec } from '../../engine/engine'
import { league, ROLE_NAMES } from '../../format'
import { EASE } from '../ease'
import { PITCH_LINES } from '../pitch'
import { ROLE_COLORS } from '../universe/roles'
import { heatImage } from '../viz/heat'
import { Radar } from '../viz/Radar'
import { gsap, ScrollTrigger } from './scroll'

type Scene = 'pitch' | 'numbers' | 'radar' | 'matches'
const SCENES: Scene[] = ['pitch', 'pitch', 'numbers', 'radar', 'matches']

export function Story({ engine, player }: { engine: Engine; player: PlayerRec }) {
  const touch = useTouchMap(player.player_id)
  const map = touch.status === 'ready' ? touch.map : null
  const [step, setStep] = useState(0)
  const fill = useMotionValue(0) // how far through step one: how many dots are down
  const steps = useRef<HTMLDivElement>(null)
  const reduced = useReducedMotion()
  const hits = useMemo(() => engine.find(player.player_id, 5), [engine, player])
  const buckets = useMemo(() => profile(engine, player), [engine, player])

  // Lenis moves the page; ScrollTrigger has to hear about it.
  useLenis(() => ScrollTrigger.update())

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      gsap.utils.toArray<HTMLElement>('.story-step').forEach((el, i) => {
        // On phones the stage holds the top ~55% of the screen: a step takes
        // over as its text clears the stage's bottom edge.
        const line = () => (window.innerWidth < 900 ? 'top 60%' : 'top 62%')
        ScrollTrigger.create({
          trigger: el,
          start: line,
          end: () => line().replace('top', 'bottom'),
          invalidateOnRefresh: true,
          onToggle: (self) => { if (self.isActive) setStep(i) },
          onUpdate: i === 0 ? (self) => fill.set(self.progress) : undefined,
        })
      })
    }, steps)
    return () => ctx.revert()
  }, [fill])

  // the touch map arrives after the layout; re-measure once it has
  useEffect(() => { ScrollTrigger.refresh() }, [map])

  const [own, mid, fin, left, centre, right] = map?.zones ?? [0, 0, 0, 0, 0, 0]
  const third = [['his own third', own], ['the middle third', mid], ['the final third', fin]] as const
  const lane = [['down the left', left], ['through the centre', centre], ['down the right', right]] as const
  const top = <T extends readonly (readonly [string, number])[]>(xs: T) => xs.reduce((a, b) => (b[1] > a[1] ? b : a))
  const [thirdName, thirdPct] = top(third)
  const [laneName, lanePct] = top(lane)
  const role = ROLE_NAMES[player.role]?.toLowerCase() ?? player.role
  const scene = SCENES[step]

  return (
    <section className="story wrap" aria-labelledby="story-title">
      <header className="story-head">
        <p className="eyebrow">How it works</p>
        <h2 id="story-title" className="story-title">One player, from his first touch to his closest match.</h2>
        <p className="muted">
          Here is {player.player} ({player.team}, {league(player.league)}), the way the engine sees him.
        </p>
      </header>

      <div className="story-body">
        <div className="story-steps" ref={steps}>
          <Step n="01" active={step === 0} title="It starts with every touch.">
            {map ? <>{player.player} touched the ball <b>{map.n.toLocaleString()}</b> times</> : <>Every touch</>} in
            his last 15 matches, and each has a place on the pitch.
            <small>The dots are sampled from his touch map: the site keeps counts per zone, never the events.</small>
          </Step>
          <Step n="02" active={step === 1} title="Together they show where he plays.">
            {map
              ? <><b>{Math.round(thirdPct)}%</b> of his touches came in {thirdName}, <b>{Math.round(lanePct)}%</b> {laneName}.</>
              : <>Where on the pitch he is on the ball.</>} Every player gets a map like this, from the
            same 15 matches his style is built from.
          </Step>
          <Step n="03" active={step === 2} title="Then the touches become 36 numbers.">
            Per-90 rates and ratios in nine groups, from passing to discipline. Counts are summed over
            the window and divided by minutes once, and small samples are shrunk toward his role:
            one take-on from one attempt is not 100%.
          </Step>
          <Step n="04" active={step === 3} title="Each one ranked against his role.">
            A {role} is compared with {role}s: every number becomes a percentile within the role,
            centred so the role median sits at zero. Without the centring, every player looked 0.96 alike.
          </Step>
          <Step n="05" active={step === 4} title="Then: whose shape is closest?">
            Cosine similarity between those shapes, role by role, across {engine.players.size.toLocaleString()} players.
            {hits.length > 0 && <> For {player.player}: {hits.slice(0, 3).map((h, i) => (
              <span key={h.player_id}>{i ? (i === 2 ? ' and ' : ', ') : ''}<b>{h.player}</b> {h.similarity.toFixed(2)}</span>
            ))}.</>}
            <span className="story-links">
              <Link to={`/player/${player.player_id}`} className="chip">His full report →</Link>
              <Link to={`/universe?p=${player.player_id}`} className="chip">Find him on the map →</Link>
            </span>
          </Step>
        </div>

        <div className="story-stage" aria-hidden="true">
          <div className="story-frame">
            <AnimatePresence mode="wait">
              {scene === 'pitch' && (
                <SceneWrap key="pitch">
                  <PitchScene map={map} fill={fill} heat={step >= 1} reduced={!!reduced} seed={player.player_id} />
                </SceneWrap>
              )}
              {scene === 'numbers' && (
                <SceneWrap key="numbers">
                  <div className="story-bars">
                    {buckets.map((b, i) => (
                      <div key={b.bucket} className="story-bar">
                        <span className="story-bar-label">{b.label} <span className="faint">{b.features.length}</span></span>
                        <span className="story-bar-track">
                          <motion.span className="story-bar-fill" initial={{ scaleX: 0 }} animate={{ scaleX: Math.max(0.02, b.pct) }}
                            transition={{ duration: 0.9, ease: EASE, delay: 0.1 + i * 0.06 }} />
                        </span>
                        <span className="story-bar-num num">{Math.round(b.pct * 100)}</span>
                      </div>
                    ))}
                    <p className="story-caption">Nine groups, 36 numbers (the count beside each name). Bar: his average percentile in the group.</p>
                  </div>
                </SceneWrap>
              )}
              {scene === 'radar' && (
                <SceneWrap key="radar">
                  <div className="story-radar">
                    <Radar axes={buckets.map((b) => b.label)} series={[{ name: player.player, values: buckets.map((b) => b.pct), tone: 'a' }]} delay={0.1} />
                    <p className="story-caption">Percentile within {player.role}. The dashed ring is the role median.</p>
                  </div>
                </SceneWrap>
              )}
              {scene === 'matches' && (
                <SceneWrap key="matches">
                  <MatchesScene engine={engine} player={player} hits={hits} />
                </SceneWrap>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>
  )
}

function Step({ n, title, active, children }: { n: string; title: string; active: boolean; children: React.ReactNode }) {
  return (
    <article className={`story-step ${active ? 'active' : ''}`}>
      <span className="story-n">{n}</span>
      <h3>{title}</h3>
      <p>{children}</p>
    </article>
  )
}

function SceneWrap({ children }: { children: React.ReactNode }) {
  return (
    <motion.div className="story-scene"
      initial={{ opacity: 0, scale: 0.96, filter: 'blur(8px)' }}
      animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
      exit={{ opacity: 0, scale: 1.03, filter: 'blur(8px)' }}
      transition={{ duration: 0.55, ease: EASE }}>
      {children}
    </motion.div>
  )
}

/** Dot positions in pitch metres, drawn from his touch map (seeded, so stable). */
function sampleDots(m: TouchMap, n: number, seed: number): Float32Array {
  let s = seed >>> 0 || 1
  const rand = () => { // mulberry32
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const cum = new Float64Array(m.cells.length)
  let total = 0
  m.cells.forEach((v, i) => { total += v; cum[i] = total })
  const out = new Float32Array(n * 2)
  for (let k = 0; k < n; k++) {
    const r = rand() * total
    let lo = 0, hi = cum.length - 1
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] < r) lo = mid + 1; else hi = mid }
    const row = Math.floor(lo / m.cols), col = lo % m.cols
    out[k * 2] = ((col + rand()) / m.cols) * 105
    out[k * 2 + 1] = ((row + rand()) / m.rows) * 68
  }
  return out
}

function PitchScene({ map, fill, heat, reduced, seed }: {
  map: TouchMap | null; fill: MotionValue<number>; heat: boolean; reduced: boolean; seed: number
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const dots = useMemo(() => (map ? sampleDots(map, Math.min(map.n, 1400), seed) : null), [map, seed])
  const url = useMemo(() => (map ? heatImage(map, 'a') : null), [map])

  const draw = () => {
    const c = canvas.current
    if (!c || !dots) return
    const rect = c.getBoundingClientRect()
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (c.width !== Math.round(rect.width * dpr)) { c.width = Math.round(rect.width * dpr); c.height = Math.round(rect.height * dpr) }
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, rect.width, rect.height)
    // the SVG's viewBox is -1 -1 107 70: map pitch metres the same way
    const sx = rect.width / 107, sy = rect.height / 70
    const shown = reduced || heat ? dots.length / 2 : Math.floor(Math.min(1, fill.get() * 1.15) * (dots.length / 2))
    ctx.globalCompositeOperation = 'lighter'
    ctx.fillStyle = 'rgba(60, 240, 160, 0.5)'
    for (let k = 0; k < shown; k++) {
      ctx.beginPath()
      ctx.arc((dots[k * 2] + 1) * sx, (dots[k * 2 + 1] + 1) * sy, 1.5, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  useMotionValueEvent(fill, 'change', draw)
  useEffect(() => {
    draw()
    const ro = new ResizeObserver(draw)
    if (canvas.current) ro.observe(canvas.current)
    return () => ro.disconnect()
  })

  return (
    <div className="story-pitch">
      <svg viewBox="-1 -1 107 70" className="story-pitch-svg">
        <rect x={0} y={0} width={105} height={68} className="heat-turf" />
        {url && (
          <motion.image href={url} x={0} y={0} width={105} height={68} preserveAspectRatio="none"
            initial={false} animate={{ opacity: heat ? 1 : 0 }} transition={{ duration: 0.9, ease: EASE }} />
        )}
        {PITCH_LINES.map((d, i) => <path key={i} d={d} className="heat-line" fill="none" strokeWidth={0.3} />)}
      </svg>
      <motion.canvas ref={canvas} className="story-dots" initial={false}
        animate={{ opacity: heat ? 0 : 1 }} transition={{ duration: 0.8, ease: EASE }} />
      <div className="story-pitch-foot"><span>his own goal</span><span>attacking →</span></div>
    </div>
  )
}

/** Everyone on the style map; then the camera flies into his neighbourhood and
 * draws threads to his closest matches. A small canvas: 1,852 dots redraw
 * cheaply every frame of the flight. */
function MatchesScene({ engine, player, hits }: { engine: Engine; player: PlayerRec; hits: Hit[] }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const reduced = useReducedMotion()
  const all = useMemo(() => [...engine.players.values()].filter((p) => p.xy), [engine])
  const near = useMemo(() => hits.filter((h) => h.xy), [hits])

  useEffect(() => {
    const c = canvas.current
    if (!c || !player.xy) return
    const xs = all.map((p) => p.xy![0]), ys = all.map((p) => p.xy![1])
    const full = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) }
    const pts = [player, ...near].map((p) => p.xy!)
    let zx0 = Math.min(...pts.map((q) => q[0])), zx1 = Math.max(...pts.map((q) => q[0]))
    let zy0 = Math.min(...pts.map((q) => q[1])), zy1 = Math.max(...pts.map((q) => q[1]))
    // at least a readable span, with room around the cluster for names
    const span = Math.max(zx1 - zx0, zy1 - zy0, 0.08) * 2.6
    const zcx = (zx0 + zx1) / 2, zcy = (zy0 + zy1) / 2
    zx0 = zcx - span / 2; zx1 = zcx + span / 2; zy0 = zcy - span / 2; zy1 = zcy + span / 2
    const start = performance.now()
    let frame = 0

    const draw = () => {
      const rect = c.getBoundingClientRect()
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      if (c.width !== Math.round(rect.width * dpr) || c.height !== Math.round(rect.height * dpr)) {
        c.width = Math.round(rect.width * dpr); c.height = Math.round(rect.height * dpr)
      }
      const ctx = c.getContext('2d')!
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const W = rect.width, H = rect.height
      ctx.clearRect(0, 0, W, H)
      const t = reduced ? 1 : Math.min(1, Math.max(0, (performance.now() - start - 500) / 1600))
      const e = 1 - Math.pow(1 - t, 3)
      const lerp = (a: number, b: number) => a + (b - a) * e
      const bx0 = lerp(full.x0, zx0), bx1 = lerp(full.x1, zx1), by0 = lerp(full.y0, zy0), by1 = lerp(full.y1, zy1)
      // fit the box, keeping the map's aspect
      const s = Math.min((W - 40) / (bx1 - bx0), (H - 40) / (by1 - by0))
      const ox = W / 2 - ((bx0 + bx1) / 2) * s, oy = H / 2 - ((by0 + by1) / 2) * s
      const at = (q: [number, number]): [number, number] => [ox + q[0] * s, oy + q[1] * s]
      const r = 1.4 + e * 2.2

      for (const p of all) {
        const [x, y] = at(p.xy!)
        if (x < -10 || y < -10 || x > W + 10 || y > H + 10) continue
        ctx.globalAlpha = 0.3
        ctx.fillStyle = ROLE_COLORS[p.role] ?? '#888'
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill()
      }
      ctx.globalAlpha = 1
      const [mx, my] = at(player.xy!)
      // threads draw out once the camera has nearly landed; names sit in a
      // column beside the cluster, joined to their dots, so a tight cluster
      // stays readable
      const th = reduced ? 1 : Math.min(1, Math.max(0, (performance.now() - start - 1700) / 700))
      const spots = near.map((h) => ({ h, xy: at(h.xy!) })).sort((a, b) => a.xy[1] - b.xy[1])
      ctx.font = '500 12.5px "Inter Variable", sans-serif'
      const labels = spots.map(({ h }) => `${h.player}  ${h.similarity.toFixed(2)}`)
      const lw = Math.max(0, ...labels.map((l) => ctx.measureText(l).width)) + 12
      const right = Math.max(mx, ...spots.map((q) => q.xy[0])) + 56
      const colX = right + lw < W - 8 ? right : Math.min(mx, ...spots.map((q) => q.xy[0])) - 56 - lw
      const gap = 26, top = my - ((spots.length - 1) * gap) / 2
      spots.forEach(({ h, xy: [hx, hy] }, i) => {
        const k = Math.min(1, Math.max(0, th * spots.length - i * 0.6))
        if (k <= 0) return
        ctx.strokeStyle = 'rgba(60, 240, 160, 0.8)'
        ctx.lineWidth = 1.5
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(mx + (hx - mx) * k, my + (hy - my) * k); ctx.stroke()
        if (k < 1) return
        ctx.fillStyle = ROLE_COLORS[h.role] ?? '#fff'
        ctx.beginPath(); ctx.arc(hx, hy, 5, 0, Math.PI * 2); ctx.fill()
        const ly = top + i * gap
        const lx = colX
        ctx.strokeStyle = 'rgba(237, 245, 241, 0.25)'
        ctx.lineWidth = 1
        ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(lx > hx ? lx - 4 : lx + lw + 4, ly); ctx.stroke()
        ctx.fillStyle = 'rgba(8, 12, 10, 0.88)'
        ctx.beginPath(); ctx.roundRect(lx, ly - 10, lw, 20, 5); ctx.fill()
        ctx.fillStyle = ROLE_COLORS[h.role] ?? '#fff'
        ctx.beginPath(); ctx.arc(lx + 9, ly, 3, 0, Math.PI * 2); ctx.fill()
        ctx.font = '500 12.5px "Inter Variable", sans-serif'
        ctx.fillStyle = '#edf5f1'
        ctx.fillText(labels[i], lx + 17, ly + 4.5)
      })
      ctx.shadowColor = 'rgba(60, 240, 160, 0.8)'; ctx.shadowBlur = 14
      ctx.fillStyle = '#3cf0a0'
      ctx.beginPath(); ctx.arc(mx, my, 4 + e * 3, 0, Math.PI * 2); ctx.fill()
      ctx.shadowBlur = 0
      if (th > 0) {
        ctx.font = '600 14px "Space Grotesk Variable", sans-serif'
        ctx.fillStyle = '#3cf0a0'
        ctx.textAlign = colX > mx ? 'right' : 'left'
        ctx.fillText(player.player, colX > mx ? mx - 12 : mx + 12, my - 10)
        ctx.textAlign = 'left'
      }
      if (!reduced && th < 1) frame = requestAnimationFrame(draw)
    }
    draw()
    const ro = new ResizeObserver(() => { cancelAnimationFrame(frame); draw() })
    ro.observe(c)
    return () => { cancelAnimationFrame(frame); ro.disconnect() }
  }, [all, near, player, reduced])

  return (
    <div className="story-map">
      <canvas ref={canvas} />
      <p className="story-caption">Every player on the style map, then his neighbourhood: lines to his five closest.</p>
    </div>
  )
}
