// A player's touches on a pitch: the exported grid (scout/touchmap.py),
// smoothed and upsampled on a small canvas, then placed in the pitch's own
// coordinates (metres) so the heat lines up with the markings. Drawn
// attacking to the right, his left touchline at the top.
import { motion, useInView, useReducedMotion } from 'motion/react'
import { useId, useMemo, useRef } from 'react'
import { useTouchMap, type TouchMap } from '../../data/touches'
import { EASE } from '../ease'
import { PITCH_LINES } from '../pitch'
import { heatImage, type Tone } from './heat'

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
