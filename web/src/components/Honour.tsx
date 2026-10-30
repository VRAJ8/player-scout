// A player's honour: a gold badge above his name on his page, and a small
// gold mark beside it wherever else he appears (search, other players' lists),
// so a visitor knows who they're looking at.
import { motion } from 'motion/react'
import { HONOURS } from '../data/honours'
import { EASE } from './ease'

function Laurel({ size = 18 }: { size?: number }) {
  // Two laurel sprigs around a star, drawn in currentColor.
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" className="laurel">
      <path d="M12 4.2l1.55 3.14 3.46.5-2.5 2.44.59 3.45L12 12.1l-3.1 1.63.59-3.45-2.5-2.44 3.46-.5z" fill="currentColor" />
      <g fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round">
        <path d="M6.2 6.5C4.3 9 4.4 13.2 7 16.2c1.4 1.6 3.2 2.6 5 3" />
        <path d="M17.8 6.5c1.9 2.5 1.8 6.7-.8 9.7-1.4 1.6-3.2 2.6-5 3" />
      </g>
      <g fill="currentColor">
        <ellipse cx="4.9" cy="10.2" rx="1.25" ry="0.65" transform="rotate(-60 4.9 10.2)" />
        <ellipse cx="5.4" cy="13.6" rx="1.25" ry="0.65" transform="rotate(-35 5.4 13.6)" />
        <ellipse cx="7.6" cy="16.6" rx="1.25" ry="0.65" transform="rotate(-10 7.6 16.6)" />
        <ellipse cx="19.1" cy="10.2" rx="1.25" ry="0.65" transform="rotate(60 19.1 10.2)" />
        <ellipse cx="18.6" cy="13.6" rx="1.25" ry="0.65" transform="rotate(35 18.6 13.6)" />
        <ellipse cx="16.4" cy="16.6" rx="1.25" ry="0.65" transform="rotate(10 16.4 16.6)" />
      </g>
    </svg>
  )
}

/** The badge above his name on his own page. */
export function HonourBadge({ id }: { id: number }) {
  const h = HONOURS[id]
  if (!h) return null
  return (
    <motion.a
      className="honour" href={h.source} target="_blank" rel="noreferrer" title={h.note}
      initial={{ opacity: 0, y: 8, scale: 0.96 }} animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ delay: 0.15, duration: 0.8, ease: EASE }}
    >
      <Laurel />
      <span className="honour-title">{h.title}</span>
      <span className="honour-year">{h.year}</span>
      <span className="sr-only">: {h.note}</span>
    </motion.a>
  )
}

/** The small mark beside his name in lists and search. */
export function HonourMark({ id }: { id: number }) {
  const h = HONOURS[id]
  if (!h) return null
  return (
    <span className="honour-mark" title={`${h.title} ${h.year}`} role="img" aria-label={`${h.title} ${h.year}`}>
      <Laurel size={14} />
    </span>
  )
}
