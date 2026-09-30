import { useEffect, useId, useRef, useState } from 'react'
import { api, type Summary } from '../api'
import { league } from '../format'

type Props = { onPick: (p: Summary) => void; autoFocus?: boolean }

export function SearchBox({ onPick, autoFocus }: Props) {
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<Summary[]>([])
  const [hitsFor, setHitsFor] = useState('') // the query `hits` answer
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const listId = useId()
  const latest = useRef('')

  useEffect(() => {
    const query = q.trim()
    if (query.length < 2) return
    latest.current = query
    const t = setTimeout(() => {
      api.players(query)
        .then((r) => {
          if (latest.current !== query) return // a newer keystroke won
          setHits(r)
          setHitsFor(query)
          setActive(0)
          setError(null)
        })
        .catch((e: Error) => setError(e.message))
    }, 150)
    return () => clearTimeout(t)
  }, [q])

  function pick(p: Summary) {
    onPick(p)
    setQ('')
    setHits([])
    setOpen(false)
  }

  function onKey(e: React.KeyboardEvent) {
    if (!showList) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => Math.min(a + 1, hits.length - 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)) }
    else if (e.key === 'Enter') { e.preventDefault(); pick(hits[active]) }
    else if (e.key === 'Escape') setOpen(false)
  }

  // Hits for a query the user has since shortened below 2 characters stay in
  // state but aren't shown.
  const visible = q.trim().length >= 2 ? hits : []
  const showList = open && visible.length > 0
  return (
    <div className="search">
      <input
        type="search"
        role="combobox"
        aria-expanded={showList}
        aria-controls={listId}
        aria-activedescendant={showList ? `${listId}-${active}` : undefined}
        aria-label="Search for a player"
        placeholder="Search a player — e.g. Declan Rice"
        value={q}
        autoFocus={autoFocus}
        onChange={(e) => { setQ(e.target.value); setOpen(true) }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 120)}
        onKeyDown={onKey}
      />
      {showList && (
        <ul className="search-list" role="listbox" id={listId}>
          {visible.map((p, i) => (
            <li
              key={p.player_id}
              id={`${listId}-${i}`}
              role="option"
              aria-selected={i === active}
              className={i === active ? 'active' : ''}
              onMouseDown={(e) => { e.preventDefault(); pick(p) }}
              onMouseEnter={() => setActive(i)}
            >
              <span className="search-name">{p.player}</span>
              <span className="search-meta">{p.team} · {p.role} · {league(p.league)}</span>
            </li>
          ))}
        </ul>
      )}
      {open && q.trim().length >= 2 && hitsFor === q.trim() && !hits.length && !error && (
        <div className="search-list search-empty">No player in the index matches “{q.trim()}”.</div>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  )
}
