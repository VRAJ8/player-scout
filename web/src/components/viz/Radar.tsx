// A player's style shape: his average within-role percentile in each of the
// model's trait groups, one spoke each. A second series (a comparison) draws
// over it in amber. Shapes grow out of the centre when they mount.
import { motion, useReducedMotion } from 'motion/react'
import { EASE } from '../ease'

export type RadarSeries = { name: string; values: number[]; tone: 'a' | 'b' }

const R = 100
const RINGS = [0.25, 0.5, 0.75, 1]

const angle = (i: number, n: number) => -Math.PI / 2 + (i * 2 * Math.PI) / n
const point = (i: number, n: number, v: number): [number, number] =>
  [Math.cos(angle(i, n)) * R * v, Math.sin(angle(i, n)) * R * v]
const shape = (values: number[]) =>
  values.map((v, i) => point(i, values.length, Math.max(0.02, v)).map((c) => c.toFixed(2)).join(',')).join(' ')
const path = (values: number[]) => `M${shape(values).replaceAll(' ', ' L')} Z`

export function Radar({ axes, series, delay = 0.2 }: { axes: string[]; series: RadarSeries[]; delay?: number }) {
  const reduced = useReducedMotion()
  const n = axes.length
  const zero = path(axes.map(() => 0))
  const summary = series.map((s) => `${s.name}: ${axes.map((a, i) => `${a} ${Math.round(s.values[i] * 100)}`).join(', ')}`).join('. ')

  return (
    <svg className="radar" viewBox="-182 -132 364 262" role="img" aria-label={`Style shape, percentile within role. ${summary}`}>
      {RINGS.map((r) => (
        <polygon key={r} className={`radar-ring ${r === 0.5 ? 'median' : ''}`} points={shape(axes.map(() => r))} />
      ))}
      {axes.map((_, i) => {
        const [x, y] = point(i, n, 1)
        return <line key={i} className="radar-spoke" x1={0} y1={0} x2={x} y2={y} />
      })}

      {series.map((s, k) => (
        <g key={s.name} className={`radar-series tone-${s.tone}`}>
          <motion.path
            d={path(s.values)}
            initial={{ d: reduced ? path(s.values) : zero, opacity: 0 }}
            animate={{ d: path(s.values), opacity: 1 }}
            transition={{ duration: 1.1, ease: EASE, delay: delay + k * 0.25 }}
          />
          {s.values.map((v, i) => {
            const [x, y] = point(i, n, Math.max(0.02, v))
            return (
              <motion.circle key={i} r={2.4} cx={x} cy={y}
                initial={{ opacity: 0, scale: 0 }} animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.4, delay: delay + k * 0.25 + 0.7 + i * 0.03 }} />
            )
          })}
        </g>
      ))}

      {axes.map((a, i) => {
        const [x, y] = point(i, n, 1.17)
        const anchor = Math.abs(x) < 8 ? 'middle' : x > 0 ? 'start' : 'end'
        return (
          <text key={a} className="radar-label" x={x} y={y + (y > 8 ? 6 : y < -8 ? -8 : 0)} textAnchor={anchor}>
            <tspan x={x}>{a}</tspan>
            <tspan x={x} dy={14} className="radar-values">
              {series.map((s, k) => (
                <tspan key={s.name} className={`tone-${s.tone}`}>{k ? ' · ' : ''}{Math.round(s.values[i] * 100)}</tspan>
              ))}
            </tspan>
          </text>
        )
      })}
    </svg>
  )
}
