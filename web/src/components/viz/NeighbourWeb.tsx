// His closest matches as a web: him at the centre, each match on a spoke (the
// closer, the more alike) and a thread between two matches when one is in
// the other's own top ten, so clusters of interchangeable players show.
import { motion, useInView, useReducedMotion } from 'motion/react'
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router'
import type { Engine, Hit, PlayerRec } from '../../engine/engine'
import { EASE } from '../ease'
import { ROLE_COLORS } from '../universe/roles'

// Wide: names beside the nodes, orbits squashed to the panel. Narrow (a phone):
// a tall web with names under the nodes, so the text stays readable.
const WIDE = { W: 640, H: 470, rMin: 112, rMax: 222, squash: 0.8, beside: true }
const NARROW = { W: 400, H: 580, rMin: 78, rMax: 150, squash: 1.5, beside: false }
const NARROW_BELOW = 520 // px of panel width

type Node = { h: Hit; x: number; y: number; a: number; t: number }

export function NeighbourWeb({ engine, player, hits }: { engine: Engine; player: PlayerRec; hits: Hit[] }) {
  const ref = useRef<SVGSVGElement>(null)
  const inView = useInView(ref, { once: true, margin: '0px 0px -10% 0px' })
  const reduced = useReducedMotion()
  const show = inView || !!reduced
  const [hover, setHover] = useState<number | null>(null)
  const [narrow, setNarrow] = useState(false)
  const glow = useId()
  const g = narrow ? NARROW : WIDE
  const { W, H } = g, CX = W / 2, CY = H / 2

  useEffect(() => {
    const el = ref.current!.parentElement!
    const ro = new ResizeObserver(([e]) => setNarrow(e.contentRect.width < NARROW_BELOW))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const { nodes, threads } = useMemo(() => {
    const top = hits.slice(0, 12)
    const sims = top.map((h) => h.similarity)
    const lo = Math.min(...sims), hi = Math.max(...sims)
    // Round the circle by role, then by similarity, so roles sit together.
    const order = [...top].sort((a, b) => a.role.localeCompare(b.role) || b.similarity - a.similarity)
    const nodes: Node[] = order.map((h, i) => {
      const a = -Math.PI / 2 + (i * 2 * Math.PI) / order.length
      const t = hi > lo ? (h.similarity - lo) / (hi - lo) : 1
      const r = g.rMax - t * (g.rMax - g.rMin)
      return { h, a, t, x: CX + Math.cos(a) * r, y: CY + Math.sin(a) * r * g.squash }
    })
    const ids = new Set(nodes.map((n) => n.h.player_id))
    const seen = new Set<string>()
    const threads: [Node, Node][] = []
    for (const n of nodes) {
      for (const m of engine.find(n.h.player_id, 10)) {
        if (!ids.has(m.player_id)) continue
        const key = [n.h.player_id, m.player_id].sort().join('-')
        if (seen.has(key)) continue
        seen.add(key)
        threads.push([n, nodes.find((o) => o.h.player_id === m.player_id)!])
      }
    }
    return { nodes, threads }
  }, [engine, hits, g, CX, CY])

  // Name positions, nudged away from the centre until they clear each other.
  const labels = useMemo(() => {
    const boxes: [number, number, number, number][] = []
    return nodes.map((n) => {
      const right = Math.cos(n.a) >= -0.05
      const meta = `${n.h.similarity.toFixed(2)} · ${n.h.role}${n.h.as !== n.h.role ? ` as ${n.h.as}` : ''}`
      const half = Math.max(n.h.player.length * 4.1, meta.length * 3.3)
      // beside: off to the outer side; under: centred, kept inside the frame
      const x = g.beside ? n.x + (right ? 13 : -13) : Math.min(W - half - 2, Math.max(half + 2, n.x))
      const anchor: 'start' | 'end' | 'middle' = g.beside ? (right ? 'start' : 'end') : 'middle'
      const left = anchor === 'start' ? x : anchor === 'end' ? x - 2 * half : x - half
      let y = g.beside ? n.y - 1 : n.y + 23
      const clash = (top: number) => boxes.some(([bx, by, bw, bh]) =>
        left < bx + bw && bx < left + 2 * half && top < by + bh && by < top + 30)
      for (let k = 0; k < 8 && clash(y - 12); k++) y += n.y >= CY ? 7 : -7
      boxes.push([left, y - 12, 2 * half, 30])
      return { x, y, anchor, meta }
    })
  }, [nodes, g, W, CY])

  const lit = (id: number) => hover == null || hover === id
  const threadLit = (a: Node, b: Node) => hover == null || hover === a.h.player_id || hover === b.h.player_id

  return (
    <svg ref={ref} className={`web ${narrow ? 'narrow' : ''}`} viewBox={`0 0 ${W} ${H}`} role="img"
      aria-label={`${player.player}'s closest matches: ${nodes.map((n) => `${n.h.player} ${n.h.similarity.toFixed(2)}`).join(', ')}`}>
      <defs>
        <radialGradient id={glow}>
          <stop offset="0%" stopColor="rgba(60, 240, 160, 0.35)" />
          <stop offset="100%" stopColor="rgba(60, 240, 160, 0)" />
        </radialGradient>
      </defs>
      {[g.rMin, (g.rMin + g.rMax) / 2, g.rMax].map((r) => (
        <ellipse key={r} className="web-orbit" cx={CX} cy={CY} rx={r} ry={r * g.squash} />
      ))}

      {threads.map(([a, b], i) => (
        <motion.line key={`${a.h.player_id}-${b.h.player_id}`} className="web-thread"
          x1={a.x} y1={a.y} x2={b.x} y2={b.y}
          initial={{ pathLength: 0, opacity: 0 }}
          animate={show ? { pathLength: 1, opacity: threadLit(a, b) ? 1 : 0.15 } : {}}
          transition={{ duration: 0.8, ease: EASE, delay: hover == null ? 1 + i * 0.02 : 0 }} />
      ))}

      {nodes.map((n, i) => (
        <motion.line key={n.h.player_id} className="web-spoke"
          x1={CX} y1={CY} x2={n.x} y2={n.y}
          stroke={ROLE_COLORS[n.h.role] ?? '#fff'} strokeWidth={1 + n.t * 2.4}
          initial={{ pathLength: 0, opacity: 0 }}
          animate={show ? { pathLength: 1, opacity: lit(n.h.player_id) ? 0.4 + n.t * 0.5 : 0.1 } : {}}
          transition={{ duration: 0.9, ease: EASE, delay: hover == null ? 0.2 + i * 0.05 : 0 }} />
      ))}

      <circle cx={CX} cy={CY} r={46} fill={`url(#${glow})`} />
      <motion.circle className="web-core" cx={CX} cy={CY} r={9}
        initial={{ scale: 0 }} animate={show ? { scale: 1 } : {}} transition={{ duration: 0.6, ease: EASE }} />
      <text className="web-core-label" x={CX} y={CY + 30} textAnchor="middle">{player.player}</text>

      {nodes.map((n, i) => {
        const { x: lx, y: ny, anchor, meta } = labels[i]
        return (
          <Link key={n.h.player_id} to={`/player/${n.h.player_id}`}
            onMouseEnter={() => setHover(n.h.player_id)} onMouseLeave={() => setHover(null)}
            onFocus={() => setHover(n.h.player_id)} onBlur={() => setHover(null)}
            aria-label={`${n.h.player}, similarity ${n.h.similarity.toFixed(2)}`}>
            <motion.g className="web-node"
              initial={{ opacity: 0, scale: 0.6 }}
              animate={show ? { opacity: lit(n.h.player_id) ? 1 : 0.35, scale: 1 } : {}}
              transition={{ duration: 0.5, ease: EASE, delay: hover == null ? 0.6 + i * 0.05 : 0 }}>
              <circle cx={n.x} cy={n.y} r={16} className="web-hit" />
              <circle cx={n.x} cy={n.y} r={5 + n.t * 3} fill={ROLE_COLORS[n.h.role] ?? '#fff'} />
              <text x={lx} y={ny} textAnchor={anchor} className="web-name">{n.h.player}</text>
              <text x={lx} y={ny + 14} textAnchor={anchor} className="web-meta">{meta}</text>
            </motion.g>
          </Link>
        )
      })}
    </svg>
  )
}
