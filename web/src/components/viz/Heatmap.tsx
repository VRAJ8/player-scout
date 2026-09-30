// A player's touches on a pitch: the exported grid (scout/touchmap.py),
// smoothed and upsampled on a small canvas, then placed in the pitch's own
// coordinates (metres) so the heat lines up with the markings. Drawn
// attacking to the right, his left touchline at the top.
import { motion, useInView, useReducedMotion } from 'motion/react'
import { useId, useMemo, useRef } from 'react'
import { useTouchMap, type TouchMap } from '../../data/touches'
import { EASE } from '../ease'
import { PITCH_LINES } from '../pitch'

export type Tone = 'a' | 'b'
type Stop = [number, [number, number, number, number]]

// intensity -> rgba; transparent where he never goes
const RAMPS: Record<Tone, Stop[]> = {
  a: [[0, [10, 40, 30, 0]], [0.16, [20, 95, 72, 0.32]], [0.42, [38, 185, 128, 0.66]], [0.72, [60, 240, 160, 0.9]], [1, [226, 255, 204, 0.97]]],
  b: [[0, [48, 28, 6, 0]], [0.16, [115, 72, 20, 0.32]], [0.42, [222, 140, 40, 0.66]], [0.72, [255, 181, 71, 0.9]], [1, [255, 242, 208, 0.97]]],
}
const W = 210, H = 136 // 2 px per metre

function ramp(stops: Stop[], v: number): [number, number, number, number] {
  let i = 1
  while (i < stops.length - 1 && v > stops[i][0]) i++
  const [t0, c0] = stops[i - 1], [t1, c1] = stops[i]
  const f = Math.min(1, Math.max(0, (v - t0) / (t1 - t0)))
  return [0, 1, 2, 3].map((k) => c0[k] + (c1[k] - c0[k]) * f) as [number, number, number, number]
}

/** The heat as a PNG data URL: blur the grid a little, then bilinear up to W x H. */
function heatImage(m: TouchMap, tone: Tone): string {
  const { cols, rows, cells } = m
  const smooth = new Float32Array(cols * rows)
  const k = [1, 2, 1]
  let top = 0
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let sum = 0, wsum = 0
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const rr = r + dr, cc = c + dc
          if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue
          const w = k[dr + 1] * k[dc + 1]
          sum += cells[rr * cols + cc] * w
          wsum += w
        }
      }
      const v = sum / wsum
      smooth[r * cols + c] = v
      if (v > top) top = v
    }
  }
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')!
  const img = ctx.createImageData(W, H)
  const stops = RAMPS[tone]
  const at = (r: number, c: number) => smooth[Math.min(rows - 1, Math.max(0, r)) * cols + Math.min(cols - 1, Math.max(0, c))]
  for (let py = 0; py < H; py++) {
    const gy = ((py + 0.5) / H) * rows - 0.5, r0 = Math.floor(gy), fy = gy - r0
    for (let px = 0; px < W; px++) {
      const gx = ((px + 0.5) / W) * cols - 0.5, c0 = Math.floor(gx), fx = gx - c0
      const v = (at(r0, c0) * (1 - fx) + at(r0, c0 + 1) * fx) * (1 - fy) + (at(r0 + 1, c0) * (1 - fx) + at(r0 + 1, c0 + 1) * fx) * fy
      const [R, G, B, A] = ramp(stops, top ? Math.pow(v / top, 0.8) : 0)
      const o = (py * W + px) * 4
      img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = A * 255
    }
  }
  ctx.putImageData(img, 0, 0)
  return canvas.toDataURL()
}

export function Heatmap({ map, tone = 'a', label }: { map: TouchMap; tone?: Tone; label: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '0px 0px -12% 0px' })
  const reduced = useReducedMotion()
  const show = inView || !!reduced
  const url = useMemo(() => heatImage(map, tone), [map, tone])
  const clip = useId()
  const [own, mid, fin, left, centre, right] = map.zones

  return (
    <div className={`heat tone-${tone}`} ref={ref}>
      <div className="heat-body">
        <svg className="heat-pitch" viewBox="-1 -1 107 70" role="img" aria-label={label}>
          <defs>
            <clipPath id={clip}>
              {/* the heat sweeps in from his own goal, the way he attacks */}
              <motion.rect x={0} y={0} height={68} initial={{ width: reduced ? 105 : 0 }}
                animate={{ width: show ? 105 : 0 }} transition={{ duration: 1.4, ease: EASE, delay: 0.25 }} />
            </clipPath>
          </defs>
          <rect className="heat-turf" x={0} y={0} width={105} height={68} />
          {Array.from({ length: 10 }, (_, i) => i % 2 === 0 && (
            <rect key={i} className="heat-stripe" x={i * 10.5} y={0} width={10.5} height={68} />
          ))}
          <image href={url} x={0} y={0} width={105} height={68} preserveAspectRatio="none" clipPath={`url(#${clip})`} />
          {PITCH_LINES.map((d, i) => (
            <motion.path key={i} d={d} className="heat-line" fill="none" strokeWidth={0.3} strokeLinecap="round"
              initial={{ pathLength: reduced ? 1 : 0 }} animate={{ pathLength: show ? 1 : 0 }}
              transition={{ duration: 1.2, ease: EASE, delay: i * 0.06 }} />
          ))}
        </svg>
        <ZoneBar className="heat-lanes" vertical show={show}
          parts={[['Left', left], ['Centre', centre], ['Right', right]]} />
      </div>
      <ZoneBar className="heat-thirds" show={show}
        parts={[['Own', own], ['Middle', mid], ['Final', fin]]} thirds />
      <div className="heat-foot small faint">
        <span>{map.n.toLocaleString()} touches · last 15 matches</span>
        <span>attacking →</span>
      </div>
    </div>
  )
}

/** Shares along one axis of the pitch, each part sized by its share. */
function ZoneBar({ parts, vertical, thirds, show, className }: {
  parts: [string, number][]; vertical?: boolean; thirds?: boolean; show: boolean; className: string
}) {
  const top = Math.max(...parts.map(([, v]) => v))
  return (
    <div className={`zones ${vertical ? 'vertical' : ''} ${className}`}>
      {parts.map(([name, v], i) => (
        <motion.div
          key={name}
          className={`zone ${v === top ? 'top' : ''}`}
          initial={{ flexGrow: 1 }}
          animate={{ flexGrow: show ? Math.max(v, 12) : 1 }}
          transition={{ duration: 1, ease: EASE, delay: 0.5 + i * 0.08 }}
          title={`${name}${thirds ? ' third' : ''}: ${v}% of his touches`}
        >
          <span className="zone-name">{name}</span>
          <span className="zone-value num">{Math.round(v)}%</span>
        </motion.div>
      ))}
    </div>
  )
}

/** The heatmap for one player, with its loading and missing states. */
export function PlayerHeatmap({ id, name, tone = 'a' }: { id: number; name: string; tone?: Tone }) {
  const state = useTouchMap(id)
  if (state.status === 'loading') return <div className="heat heat-skeleton skeleton" />
  if (state.status === 'error') return <p className="muted small">The touch maps didn’t load. Reload to try again.</p>
  if (!state.map) return <p className="muted small">No touch map for {name}.</p>
  return <Heatmap map={state.map} tone={tone} label={`Where ${name} touches the ball, attacking to the right`} />
}
