import { ReactLenis, useLenis } from 'lenis/react'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router'
import { useData } from '../data/hooks'
import { date } from '../format'
import { EASE } from './ease'

const LINKS = [
  { to: '/explore', label: 'Explore' },
  { to: '/universe', label: 'Universe' },
  { to: '/daily', label: 'Daily' },
  { to: '/player-or-team', label: 'Write-up' },
  { to: 'https://github.com/VRAJ8/player-scout', label: 'Code', external: true },
]

export function SmoothScroll({ children }: { children: ReactNode }) {
  const reduced = useReducedMotion()
  if (reduced) return <>{children}</>
  return <ReactLenis root options={{ lerp: 0.1, wheelMultiplier: 1 }}>{children}</ReactLenis>
}

/** Back to the top on every route change, without animating the jump. */
export function ScrollToTop() {
  const { pathname } = useLocation()
  const lenis = useLenis()
  useEffect(() => {
    if (lenis) lenis.scrollTo(0, { immediate: true })
    else window.scrollTo(0, 0)
  }, [pathname, lenis])
  return null
}

export function Nav() {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 12)
    on()
    window.addEventListener('scroll', on, { passive: true })
    return () => window.removeEventListener('scroll', on)
  }, [])
  return (
    <motion.header
      className={`nav ${scrolled ? 'scrolled' : ''}`}
      initial={{ y: -40, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.8, ease: EASE, delay: 0.1 }}
    >
      <NavLink to="/" className="brand" aria-label="player-scout home">
        <span className="brand-mark" aria-hidden="true" />
        <span className="brand-text">player-scout</span>
      </NavLink>
      <nav className="nav-links" aria-label="Main">
        {LINKS.map((l) =>
          l.external ? (
            <a key={l.to} className="nav-link external" href={l.to} target="_blank" rel="noreferrer">{l.label} ↗</a>
          ) : (
            <NavLink key={l.to} to={l.to} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
              {({ isActive }) => (
                <>
                  {isActive && <motion.span layoutId="nav-pill" className="nav-pill" transition={{ duration: 0.5, ease: EASE }} />}
                  {l.label}
                </>
              )}
            </NavLink>
          ),
        )}
      </nav>
    </motion.header>
  )
}

export function Backdrop() {
  return (
    <div className="backdrop" aria-hidden="true">
      <div className="grain" />
    </div>
  )
}

export function Footer() {
  const data = useData()
  const { pathname } = useLocation()
  const meta = data.meta
  // The universe and the daily game are full-screen maps with their own credit line.
  if (pathname === '/universe' || pathname === '/daily') return null
  return (
    <footer className="footer">
      <span>
        Event data: WhoScored (Opta) · xG and xA: our own model, from the same events · an independent, non-commercial project
      </span>
      <span>
        {meta ? `${meta.players.toLocaleString()} players · data to ${date(meta.latest_match)}` : ''}
        {' · '}
        <a href="https://github.com/VRAJ8/player-scout" target="_blank" rel="noreferrer">Source on GitHub</a>
      </span>
    </footer>
  )
}

/** Wraps each page: fades and lifts in, fades out. */
export function Page({ children, className = '' }: { children: ReactNode; className?: string }) {
  return (
    <motion.main
      className={`page ${className}`}
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -16 }}
      transition={{ duration: 0.6, ease: EASE }}
    >
      {children}
    </motion.main>
  )
}
