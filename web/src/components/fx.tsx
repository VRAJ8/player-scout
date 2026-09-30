// Motion building blocks. Everything here respects prefers-reduced-motion
// through <MotionConfig reducedMotion="user"> in App.
import { animate, motion, useInView, useReducedMotion } from 'motion/react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { EASE } from './ease'

/** Fades and rises into view, once. */
export function Reveal({ children, delay = 0, y = 28, className, as = 'div' }: {
  children: ReactNode; delay?: number; y?: number; className?: string; as?: 'div' | 'section' | 'li' | 'p'
}) {
  const M = motion[as]
  return (
    <M
      className={className}
      initial={{ opacity: 0, y, filter: 'blur(6px)' }}
      whileInView={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
      viewport={{ once: true, margin: '-10% 0px' }}
      transition={{ duration: 0.9, ease: EASE, delay }}
    >
      {children}
    </M>
  )
}

/** A headline revealed word by word, each word rising out of a mask. */
export function SplitWords({ text, className, delay = 0, stagger = 0.07 }: {
  text: string; className?: string; delay?: number; stagger?: number
}) {
  return (
    <span className={className} aria-label={text}>
      {text.split(' ').map((w, i) => (
        <span key={i} aria-hidden="true" style={{ display: 'inline-block', overflow: 'hidden', verticalAlign: 'top', paddingBottom: '0.08em' }}>
          <motion.span
            style={{ display: 'inline-block' }}
            initial={{ y: '110%', rotate: 4 }}
            animate={{ y: '0%', rotate: 0 }}
            transition={{ duration: 1, ease: EASE, delay: delay + i * stagger }}
          >
            {w}{i < text.split(' ').length - 1 ? ' ' : ''}
          </motion.span>
        </span>
      ))}
    </span>
  )
}

/** Counts up to `value` when it scrolls into view. */
export function Counter({ value, decimals = 0, duration = 1.6, className }: {
  value: number; decimals?: number; duration?: number; className?: string
}) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true, margin: '-10% 0px' })
  const reduced = useReducedMotion()
  const [shown, setShown] = useState(reduced ? value : 0)
  useEffect(() => {
    if (!inView || reduced) return
    const controls = animate(0, value, { duration, ease: EASE, onUpdate: setShown })
    return () => controls.stop()
  }, [inView, value, duration, reduced])
  const text = (reduced ? value : shown).toLocaleString('en-GB', {
    minimumFractionDigits: decimals, maximumFractionDigits: decimals,
  })
  return <span ref={ref} className={className}>{text}</span>
}

/** A football pitch (105 x 68) that draws itself, line by line. */
export function Pitch({ className, delay = 0, duration = 2.2, strokeWidth = 0.35 }: {
  className?: string; delay?: number; duration?: number; strokeWidth?: number
}) {
  const lines = [
    'M0,0 H105 V68 H0 Z',                          // touchlines and goal lines
    'M52.5,0 V68',                                 // halfway line
    'M52.5,24.85 a9.15,9.15 0 1,0 0.001,0',        // centre circle
    'M0,13.84 H16.5 V54.16 H0',                    // left penalty area
    'M105,13.84 H88.5 V54.16 H105',                // right penalty area
    'M0,24.84 H5.5 V43.16 H0',                     // left six-yard box
    'M105,24.84 H99.5 V43.16 H105',                // right six-yard box
    'M16.5,26.69 a9.15,9.15 0 0,1 0,14.62',        // left D
    'M88.5,26.69 a9.15,9.15 0 0,0 0,14.62',        // right D
  ]
  return (
    <svg className={className} viewBox="-1 -1 107 70" fill="none" aria-hidden="true">
      {lines.map((d, i) => (
        <motion.path
          key={i}
          d={d}
          stroke="currentColor"
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          initial={{ pathLength: 0, opacity: 0 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration, ease: EASE, delay: delay + i * 0.12 }}
        />
      ))}
      <motion.circle cx="52.5" cy="34" r="0.6" fill="currentColor"
        initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: delay + 1.2, duration: 0.6 }} />
    </svg>
  )
}

/** Animated horizontal bar for a 0-1 value. */
export function Bar({ value, tone = 'a', delay = 0 }: { value: number; tone?: 'a' | 'b'; delay?: number }) {
  return (
    <span className="bar" aria-hidden="true">
      <motion.span
        className={`bar-fill ${tone}`}
        initial={{ scaleX: 0 }}
        animate={{ scaleX: Math.max(0.02, value) }}
        transition={{ duration: 0.9, ease: EASE, delay }}
      />
    </span>
  )
}
