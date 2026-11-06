import { AnimatePresence, motion } from 'motion/react'
import { useId, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'
import { findPlayers, useEngine } from '../data/hooks'
import type { Engine, PlayerRec } from '../engine/engine'
import { league } from '../format'
import { EASE } from './ease'
import { HonourMark } from './Honour'

type Props = {
  compact?: boolean; autoFocus?: boolean; placeholder?: string; onPick?: (p: PlayerRec) => void
  /** Search this index rather than the site's 15-match one. */
  index?: Engine
}

export function SearchBox({ compact, autoFocus, placeholder = 'Search any player — try “Pedri”', onPick, index }: Props) {
  const form = useEngine()
  const engine = index ?? form
  const navigate = useNavigate()
  const [q, setQ] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const listId = useId()
  const hits = useMemo(() => (engine ? findPlayers(engine, q) : []), [engine, q])
  const showList = open && hits.length > 0

  function pick(p: PlayerRec) {
    setQ('')
    setOpen(false)
    if (onPick) onPick(p)
    else navigate(`/player/${p.player_id}`)
  }

  function onKey(e: React.KeyboardEvent) {
    if (!showList) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => Math.min(a + 1, hits.length - 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)) }
    else if (e.key === 'Enter') { e.preventDefault(); pick(hits[Math.min(active, hits.length - 1)]) }
    else if (e.key === 'Escape') setOpen(false)
  }

  return (
    <div className={`search ${compact ? 'compact' : ''}`}>
      <svg className="search-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
        <path d="M20 20l-3.5-3.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
      <input
        type="search"
        role="combobox"
        aria-expanded={showList}
        aria-controls={listId}
        aria-activedescendant={showList ? `${listId}-${active}` : undefined}
        aria-label="Search for a player"
        placeholder={engine ? placeholder : 'Loading players…'}
        disabled={!engine}
        value={q}
        autoFocus={autoFocus}
        onChange={(e) => { setQ(e.target.value); setOpen(true); setActive(0) }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 120)}
        onKeyDown={onKey}
      />
      <AnimatePresence>
        {showList && (
          <motion.ul
            className="search-list"
            role="listbox"
            id={listId}
            initial={{ opacity: 0, y: -6, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.98 }}
            transition={{ duration: 0.25, ease: EASE }}
          >
            {hits.map((p, i) => (
              <li
                key={p.player_id}
                id={`${listId}-${i}`}
                role="option"
                aria-selected={i === active}
                className={i === active ? 'active' : ''}
                onMouseDown={(e) => { e.preventDefault(); pick(p) }}
                onMouseEnter={() => setActive(i)}
              >
                <span className="search-name">{p.player}<HonourMark id={p.player_id} /></span>
                <span className="search-meta">{p.team} · {p.roles.join('/')} · {league(p.league)}</span>
              </li>
            ))}
          </motion.ul>
        )}
      </AnimatePresence>
      {open && q.trim().length >= 2 && engine && !hits.length && (
        <div className="search-list search-empty">No player in the index matches “{q.trim()}”.</div>
      )}
    </div>
  )
}
