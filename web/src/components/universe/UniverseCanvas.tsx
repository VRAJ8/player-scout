// Every player on one canvas, placed by playing style (the t-SNE map written by
// scripts/export_site.py). Canvas 2D: ~1,900 points redraw in well under a
// frame. Camera and animation state live in refs, so React never re-renders
// per frame; the page drives the camera through the `camera` prop.
import { quadtree, type Quadtree } from 'd3-quadtree'
import { select } from 'd3-selection'
import 'd3-transition'
import { zoom as d3zoom, zoomIdentity, type ZoomBehavior, type ZoomTransform } from 'd3-zoom'
import { useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'
import type { PlayerRec } from '../../engine/engine'
import { ROLE_COLORS, ROLE_PLURAL } from './roles'

export type Camera =
  | { kind: 'fly'; id: number; nonce: number }
  | { kind: 'zoom'; by: number; nonce: number }
  | { kind: 'reset'; nonce: number }

export type HoverInfo = { p: PlayerRec; x: number; y: number }

/** Screen space, in px from each edge, that overlays cover. */
export type Insets = { top: number; right: number; bottom: number; left: number }

/** A player picked out in a colour, named, with the rest of the map still lit. */
export type Mark = { id: number; color: string }

type Pt = { p: PlayerRec; bx: number; by: number; delay: number }

type Props = {
  players: PlayerRec[]
  hidden: Set<string>
  selected: number | null
  matches: number[]
  camera: Camera | null
  /** The map rests inside what these overlays leave free... */
  fit: Insets
  /** ...and a flown-to player lands in the middle of what these leave free. */
  focus: Insets
  onSelect: (id: number | null) => void
  onHover: (h: HoverInfo | null) => void
  marks?: Mark[]
  /** No zoom or pan, so a phone can scroll past the map. */
  still?: boolean
}

const INTRO_MS = 1900
const ACCENT = '#3cf0a0'
const NO_MARKS: Mark[] = []

export function UniverseCanvas({ players, hidden, selected, matches, camera, fit, focus: focusInsets, onSelect, onHover, marks = NO_MARKS, still }: Props) {
  const reduced = useReducedMotion()
  const canvas = useRef<HTMLCanvasElement>(null)
  const pts = useRef<Pt[]>([])
  const tree = useRef<Quadtree<Pt> | null>(null)
  const size = useRef({ w: 0, h: 0, dpr: 1 })
  const origin = useRef({ x: 0, y: 0 }) // where the intro flies out from
  const t = useRef<ZoomTransform>(zoomIdentity)
  const zoomer = useRef<ZoomBehavior<HTMLCanvasElement, unknown> | null>(null)
  const start = useRef(0)
  const frame = useRef(0)
  const hover = useRef<Pt | null>(null)
  // The latest props, for the draw loop and pointer handlers.
  const live = useRef({ hidden, selected, matches, marks, reduced, focus: focusInsets })
  live.current = { hidden, selected, matches, marks, reduced, focus: focusInsets }
  // The player the camera was last sent to, until the viewer pans or zooms:
  // a re-layout (a font landing late, a resize) re-aims at him rather than
  // leaving the camera pointed where the dots used to be.
  const aim = useRef<{ id: number; flying: boolean } | null>(null)

  function draw() {
    const c = canvas.current
    if (!c) return
    const ctx = c.getContext('2d')!
    const { w, h, dpr } = size.current
    const { k, x: tx, y: ty } = t.current
    const { hidden, selected, matches, marks, reduced } = live.current
    const now = performance.now()
    const elapsed = reduced ? Infinity : now - start.current
    const matchSet = new Set(matches)
    const markColor = new Map(marks.map((m) => [m.id, m.color]))
    const marked = marks.length ? pts.current.filter((q) => markColor.has(q.p.player_id)) : []
    const focus = selected != null
    const { x: cx, y: cy } = origin.current

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    // Intro: every point flies out from the centre, the outer ones last.
    const grow = (q: Pt) => easeOut(clamp01((elapsed - q.delay) / (INTRO_MS - 700)))
    const pos = (q: Pt): [number, number] => {
      const e = grow(q)
      return [(cx + (q.bx - cx) * e) * k + tx, (cy + (q.by - cy) * e) * k + ty]
    }
    const r = Math.min(7, 1.8 * Math.sqrt(k))
    const visible = (x: number, y: number, pad = 20) => x > -pad && y > -pad && x < w + pad && y < h + pad

    // glow pass: additive halos give the dense regions a nebula look
    ctx.globalCompositeOperation = 'lighter'
    for (const q of pts.current) {
      if (hidden.has(q.p.role)) continue
      if (focus && q.p.player_id !== selected && !matchSet.has(q.p.player_id)) continue
      const [x, y] = pos(q)
      if (!visible(x, y)) continue
      ctx.fillStyle = withAlpha(ROLE_COLORS[q.p.role] ?? '#fff', 0.07 * grow(q))
      ctx.beginPath()
      ctx.arc(x, y, r * 3.2, 0, Math.PI * 2)
      ctx.fill()
    }

    // lines from the selected player to his closest matches
    const sel = focus ? pts.current.find((q) => q.p.player_id === selected) : undefined
    if (sel) {
      const [sx, sy] = pos(sel)
      for (const q of pts.current) {
        if (!matchSet.has(q.p.player_id) || hidden.has(q.p.role)) continue
        const [mx, my] = pos(q)
        const g = ctx.createLinearGradient(sx, sy, mx, my)
        g.addColorStop(0, withAlpha(ACCENT, 0.9))
        g.addColorStop(1, withAlpha(ROLE_COLORS[q.p.role] ?? '#fff', 0.6))
        ctx.strokeStyle = g
        ctx.lineWidth = 1.4
        ctx.beginPath()
        ctx.moveTo(sx, sy)
        const bend = 0.16
        ctx.quadraticCurveTo((sx + mx) / 2 - (my - sy) * bend, (sy + my) / 2 + (mx - sx) * bend, mx, my)
        ctx.stroke()
      }
    }
    ctx.globalCompositeOperation = 'source-over'

    // points
    for (const q of pts.current) {
      if (hidden.has(q.p.role)) continue
      const [x, y] = pos(q)
      if (!visible(x, y)) continue
      const isSel = q.p.player_id === selected, isMatch = matchSet.has(q.p.player_id)
      const dim = focus && !isSel && !isMatch
      ctx.fillStyle = withAlpha(ROLE_COLORS[q.p.role] ?? '#ccc', (dim ? 0.18 : 0.9) * grow(q))
      ctx.beginPath()
      ctx.arc(x, y, isSel ? r * 1.9 : isMatch ? r * 1.45 : r, 0, Math.PI * 2)
      ctx.fill()
      // a hybrid wears a ring in his second role's colour
      if (!dim && q.p.roles.length > 1 && k > 1.8) {
        ctx.strokeStyle = withAlpha(ROLE_COLORS[q.p.roles[1]] ?? '#fff', 0.95)
        ctx.lineWidth = 1.2
        ctx.stroke()
      }
    }

    // role names over their regions, fading out as you zoom in
    const roleAlpha = clamp01((elapsed - INTRO_MS * 0.6) / 700) * clamp01(1 - (k - 1.2) / 1.6) * (focus ? 0.3 : 0.8)
    if (roleAlpha > 0.01) {
      ctx.font = `600 ${w < 640 ? 10 : 13}px "Space Grotesk Variable", sans-serif`
      ctx.textAlign = 'center'
      ctx.shadowColor = 'rgba(0, 0, 0, 0.9)'
      ctx.shadowBlur = 10
      const placed: Box[] = []
      for (const [role, bx, by] of centroids(pts.current)) {
        if (hidden.has(role)) continue
        const text = (ROLE_PLURAL[role] ?? role).toUpperCase()
        const tw = ctx.measureText(text).width
        const x = bx * k + tx
        let y = by * k + ty
        // nudge down until it clears the names already placed
        while (placed.some((b) => overlap(b, [x - tw / 2, y - 12, tw, 16]))) y += 16
        placed.push([x - tw / 2, y - 12, tw, 16])
        ctx.fillStyle = withAlpha(ROLE_COLORS[role] ?? '#fff', roleAlpha)
        ctx.fillText(text, x, y)
      }
      ctx.shadowBlur = 0
    }

    // marks: a pool of their colour on the map, then the dot on top
    ctx.globalCompositeOperation = 'lighter'
    for (const q of marked) {
      const [x, y] = pos(q)
      const color = markColor.get(q.p.player_id)!
      const reach = Math.max(30, r * 11)
      const g = ctx.createRadialGradient(x, y, 0, x, y, reach)
      g.addColorStop(0, withAlpha(color, 0.5 * grow(q)))
      g.addColorStop(1, withAlpha(color, 0))
      ctx.fillStyle = g
      ctx.beginPath()
      ctx.arc(x, y, reach, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.globalCompositeOperation = 'source-over'
    for (const q of marked) {
      const [x, y] = pos(q)
      ctx.fillStyle = markColor.get(q.p.player_id)!
      ctx.beginPath()
      ctx.arc(x, y, r * 1.9, 0, Math.PI * 2)
      ctx.fill()
      ctx.strokeStyle = '#edf5f1'
      ctx.lineWidth = 1.4
      ctx.stroke()
    }

    // selection pulse
    if (sel) {
      const [x, y] = pos(sel)
      const phase = reduced ? 0.45 : (now % 1700) / 1700
      ctx.strokeStyle = withAlpha(ACCENT, 0.85 * (1 - phase))
      ctx.lineWidth = 1.6
      ctx.beginPath()
      ctx.arc(x, y, r * 2 + phase * 18, 0, Math.PI * 2)
      ctx.stroke()
    }
    if (hover.current && !hidden.has(hover.current.p.role)) {
      const [x, y] = pos(hover.current)
      ctx.strokeStyle = '#edf5f1'
      ctx.lineWidth = 1.5
      ctx.beginPath()
      ctx.arc(x, y, r * 2.3, 0, Math.PI * 2)
      ctx.stroke()
    }

    // names: the selection and his matches always; the busiest players in
    // view once zoomed in, skipping any that would overlap
    ctx.font = '500 12px "Inter Variable", sans-serif'
    ctx.textAlign = 'left'
    const taken: Box[] = []
    const label = (q: Pt, strong: boolean) => {
      const [x, y] = pos(q)
      if (!visible(x, y, 0)) return false
      const bw = ctx.measureText(q.p.player).width + 12
      // right of the dot, then left, then the four diagonals
      const spots: Box[] = [
        [x + 9, y - 10, bw, 20], [x - 9 - bw, y - 10, bw, 20],
        [x + 6, y + 6, bw, 20], [x + 6, y - 26, bw, 20],
        [x - 6 - bw, y + 6, bw, 20], [x - 6 - bw, y - 26, bw, 20],
      ]
      let box = spots.find((b) => !taken.some((t) => overlap(t, b)))
      if (!box) {
        if (!strong) return false
        box = spots[0]
      }
      taken.push(box)
      ctx.fillStyle = strong ? 'rgba(6, 8, 8, 0.85)' : 'rgba(6, 8, 8, 0.62)'
      ctx.beginPath()
      ctx.roundRect(...box, 6)
      ctx.fill()
      ctx.fillStyle = strong ? '#edf5f1' : 'rgba(237, 245, 241, 0.78)'
      ctx.fillText(q.p.player, box[0] + 6, box[1] + 14)
      return true
    }
    if (sel) {
      label(sel, true)
      for (const q of pts.current) if (matchSet.has(q.p.player_id) && !hidden.has(q.p.role)) label(q, true)
    }
    for (const q of marked) if (q.p.player_id !== selected && !matchSet.has(q.p.player_id)) label(q, true)
    if (k >= 4 && elapsed > INTRO_MS && !focus) {
      let n = 0
      for (const q of pts.current) {
        if (n >= 140) break
        if (!hidden.has(q.p.role) && label(q, false)) n++
      }
    }

    if (elapsed < INTRO_MS || (sel && !reduced)) frame.current = requestAnimationFrame(draw)
  }
  const drawRef = useRef(draw)
  drawRef.current = draw
  const redraw = useRef(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(() => drawRef.current())
  }).current

  // layout: canvas size, base positions, hit-test tree
  function layout() {
    const c = canvas.current
    if (!c) return
    const rect = c.getBoundingClientRect()
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    size.current = { w: rect.width, h: rect.height, dpr }
    c.width = Math.round(rect.width * dpr)
    c.height = Math.round(rect.height * dpr)
    // Fit the map's bounding box to the free box, with a little air.
    const placed = players.filter((p) => p.xy)
    const xs = placed.map((p) => p.xy![0]), ys = placed.map((p) => p.xy![1])
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const bw = Math.max(120, rect.width - fit.left - fit.right)
    const bh = Math.max(120, rect.height - fit.top - fit.bottom)
    const s = 0.94 * Math.min(bw / (x1 - x0), bh / (y1 - y0))
    const ox = fit.left + bw / 2, oy = fit.top + bh / 2
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2
    origin.current = { x: ox, y: oy }
    const old = new Map(pts.current.map((q) => [q.p.player_id, q.delay]))
    pts.current = placed
      // busiest first, so they win the fight for a name label
      .sort((a, b) => (b.minutes ?? 0) - (a.minutes ?? 0))
      .map((p) => ({
        p,
        bx: ox + (p.xy![0] - mx) * s,
        by: oy + (p.xy![1] - my) * s,
        delay: old.get(p.player_id) ?? Math.hypot(p.xy![0], p.xy![1]) * 520 + Math.random() * 160,
      }))
    tree.current = quadtree<Pt>().x((q) => q.bx).y((q) => q.by).addAll(pts.current)
    if (aim.current) flyTo(aim.current.id, aim.current.flying)
    redraw()
  }

  /** Frame a player and his matches together; a tight cluster zooms in
   * further, matches scattered across the map keep it wide. */
  function flyTo(id: number, animate: boolean) {
    const z = zoomer.current, c = canvas.current
    if (!z || !c) return
    const { hidden, matches, reduced, focus: f } = live.current
    const ids = new Set([id, ...matches])
    const group = pts.current.filter((q) => ids.has(q.p.player_id) && (q.p.player_id === id || !hidden.has(q.p.role)))
    if (!group.some((q) => q.p.player_id === id)) return
    const xs = group.map((q) => q.bx), ys = group.map((q) => q.by)
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const { w, h } = size.current
    const fw = w - f.left - f.right, fh = h - f.top - f.bottom
    // room for the name labels, which hang off to the right of each dot:
    // 40px of margin on the left, 120px on the right
    const k = Math.max(1, Math.min(6, (fw - 160) / Math.max(x1 - x0, 1), (fh - 80) / Math.max(y1 - y0, 1)))
    const target = zoomIdentity
      .translate(f.left + fw / 2 - 40, f.top + fh / 2)
      .scale(k)
      .translate(-(x0 + x1) / 2, -(y0 + y1) / 2)
    const sel = select(c)
    if (!animate || reduced) {
      // reduced motion, or a re-aim after the flight: straight there
      sel.interrupt()
      z.transform(sel, target)
      aim.current = { id, flying: false }
      return
    }
    // let the intro land before moving the camera
    const wait = Math.max(0, INTRO_MS - 500 - (performance.now() - start.current))
    aim.current = { id, flying: true }
    const flight = sel.transition().delay(wait).duration(1400)
    flight.on('end.aim', () => { if (aim.current?.id === id) aim.current.flying = false })
    z.transform(flight, target)
  }
  const layoutRef = useRef(layout)
  layoutRef.current = layout

  useEffect(() => {
    start.current = performance.now()
    pts.current = []
    layoutRef.current()
    const ro = new ResizeObserver(() => layoutRef.current())
    ro.observe(canvas.current!)
    return () => { ro.disconnect(); cancelAnimationFrame(frame.current) }
  }, [players])

  useEffect(() => { layoutRef.current() }, [fit.top, fit.right, fit.bottom, fit.left])

  // zoom and pan
  useEffect(() => {
    if (still) return
    const c = canvas.current!
    const z = d3zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([0.7, 14])
      .on('zoom', (e: { transform: ZoomTransform; sourceEvent: Event | null }) => {
        if (e.sourceEvent) aim.current = null // the viewer took the camera
        t.current = e.transform
        redraw()
      })
    zoomer.current = z
    select(c).call(z).on('dblclick.zoom', null)
    return () => { select(c).on('.zoom', null) }
  }, [redraw, still])

  useEffect(() => { redraw() }, [hidden, selected, matches, marks, reduced, redraw])

  // camera moves requested by the page
  useEffect(() => {
    const z = zoomer.current
    if (!camera || !z) return
    if (camera.kind === 'fly') { flyTo(camera.id, true); return }
    aim.current = null
    const sel = select(canvas.current!)
    const wait = reduced ? 0 : Math.max(0, INTRO_MS - 500 - (performance.now() - start.current))
    // reduced motion jumps straight there, without waiting on a frame
    const move = (duration: number) => (reduced ? sel : sel.transition().delay(wait).duration(duration))
    if (camera.kind === 'zoom') z.scaleBy(move(450), camera.by)
    else z.transform(move(900), zoomIdentity)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera])

  function pick(e: React.PointerEvent | React.MouseEvent): Pt | null {
    const rect = canvas.current!.getBoundingClientRect()
    const [x, y] = t.current.invert([e.clientX - rect.left, e.clientY - rect.top])
    const q = tree.current?.find(x, y, 14 / t.current.k) ?? null
    return q && !live.current.hidden.has(q.p.role) ? q : null
  }

  return (
    <canvas
      ref={canvas}
      className="universe-canvas"
      data-lenis-prevent
      role="img"
      aria-label="A map of every player, placed by playing style: the closer two dots, the more alike they play. Attackers sit to the left, defenders to the right."
      onPointerMove={(e) => {
        const q = pick(e)
        if (q !== hover.current) { hover.current = q; redraw() }
        canvas.current!.style.cursor = q ? 'pointer' : 'grab'
        onHover(q && e.pointerType === 'mouse' ? { p: q.p, x: e.clientX, y: e.clientY } : null)
      }}
      onPointerLeave={() => { hover.current = null; onHover(null); redraw() }}
      onClick={(e) => { onSelect(pick(e)?.p.player_id ?? null) }}
    />
  )
}

type Box = [number, number, number, number]

let centroidCache: { src: Pt[]; out: [string, number, number][] } | null = null
function centroids(pts: Pt[]): [string, number, number][] {
  if (centroidCache?.src === pts) return centroidCache.out
  const acc = new Map<string, [number, number, number]>()
  for (const q of pts) {
    const a = acc.get(q.p.role) ?? [0, 0, 0]
    acc.set(q.p.role, [a[0] + q.bx, a[1] + q.by, a[2] + 1])
  }
  const out = [...acc].map(([role, [x, y, n]]): [string, number, number] => [role, x / n, y / n])
  centroidCache = { src: pts, out }
  return out
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v))
const easeOut = (v: number) => 1 - Math.pow(1 - v, 3)
const overlap = (a: Box, b: Box) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]

function withAlpha(hex: string, a: number) {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`
}
