// The guesses so far and how close each came, then the result.
import { motion } from 'motion/react'
import { useEffect, useState, type CSSProperties } from 'react'
import { Link } from 'react-router'
import type { Engine, PlayerRec } from '../../engine/engine'
import { league, ROLE_NAMES } from '../../format'
import { BAND_COLORS, MAX_GUESSES, msToNextFile, shareText, type Closeness } from '../../game/daily'
import { EASE } from '../ease'

/** `slots`: draw the guesses still to come too, when there's room for them. */
export function Board({ engine, guesses, slots }: { engine: Engine; guesses: Closeness[]; slots: boolean }) {
  return (
    <ol className="board" aria-label="Your guesses">
      {Array.from({ length: slots ? MAX_GUESSES : guesses.length }, (_, i) => {
        const g = guesses[i]
        if (!g) return <li key={i} className="board-row empty"><span className="board-n num">{i + 1}</span></li>
        const p = engine.player(g.id)
        return (
          <motion.li
            key={g.id} className="board-row" style={{ '--heat': BAND_COLORS[g.band] } as CSSProperties}
            initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.45, ease: EASE }}
          >
            <span className="board-n num">{i + 1}</span>
            <span className="board-who">
              <span className="board-name">{p.player}</span>
              <span className="board-sub">{p.team} · {p.roles.join('/')}</span>
            </span>
            <span className="board-score num">{Math.round(g.heat)}</span>
            <span className="board-bar" aria-hidden="true">
              <motion.span initial={{ scaleX: 0 }} animate={{ scaleX: g.heat / 100 }} transition={{ duration: 0.9, ease: EASE, delay: 0.1 }} />
            </span>
            <span className="board-verdict">
              {g.verdict}{g.rank != null && <span className="faint"> · #{g.rank} of {g.of} in the role</span>}
            </span>
          </motion.li>
        )
      })}
    </ol>
  )
}

type ResultProps = { player: PlayerRec; n: number; today: number; guesses: Closeness[]; won: boolean; streak: number; canShare: boolean }

export function Result({ player, n, today, guesses, won, streak, canShare }: ResultProps) {
  const [shared, setShared] = useState(false)

  async function share() {
    const text = shareText(n, guesses, won)
    try {
      if (canShare && navigator.share) await navigator.share({ text })
      else {
        await navigator.clipboard.writeText(text)
        setShared(true)
      }
    } catch {
      // the sheet was dismissed, or the clipboard refused: nothing to undo
    }
  }

  return (
    <motion.div className="file-result" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease: EASE }}>
      <motion.span
        className={`stamp ${won ? '' : 'closed'}`}
        initial={{ scale: 1.8, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.35, ease: EASE, delay: 0.2 }}
      >
        {won ? 'Identified' : 'File closed'}
      </motion.span>
      <h2 className="file-result-name"><Link to={`/player/${player.player_id}`}>{player.player}</Link></h2>
      <p className="muted small">
        {player.team} · {ROLE_NAMES[player.role] ?? player.role} · {league(player.league)}
      </p>
      <p className="file-result-line">
        {won ? `Found on guess ${guesses.length} of ${MAX_GUESSES}.` : `Not found in ${MAX_GUESSES} guesses.`}
        {streak > 1 && ` ${streak} in a row.`}
      </p>
      <div className="file-result-actions">
        <button className="btn" onClick={share}>{shared ? 'Copied' : 'Share the result'}</button>
        <Link className="btn ghost" to={`/player/${player.player_id}`}>Full file →</Link>
      </div>
      {/* on a phone the map is at the foot of the page */}
      <a className="daily-to-map small" href="#daily-map">See the search on the map ↓</a>
      <p className="faint small file-result-next">
        {n < today ? <Link to="/daily">Back to today’s file</Link> : <NextFile />}
        {n > 1 && <> · <Link to={`/daily?n=${n - 1}`}>File No. {n - 1}</Link></>}
      </p>
    </motion.div>
  )
}

function NextFile() {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 30_000)
    return () => clearInterval(t)
  }, [])
  const minutes = Math.ceil(msToNextFile(now) / 60_000)
  return <>Next file in {Math.floor(minutes / 60)} h {minutes % 60} min</>
}
