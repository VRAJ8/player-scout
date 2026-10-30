// A player's scouting report: the headline and how he plays, the rest behind a
// toggle. Written by a language model from the facts on this page and checked
// against them (scout/reports.py), so it says so, and when.
import { AnimatePresence, motion } from 'motion/react'
import { useState } from 'react'
import { Link } from 'react-router'
import { useReport } from '../data/reports'
import { date } from '../format'
import { EASE } from './ease'
import { Reveal } from './fx'

export function ScoutingReport({ id }: { id: number }) {
  const state = useReport(id)
  const [open, setOpen] = useState(false)
  if (state.status !== 'ready') return null
  const r = state.report
  const notes = [['Level', r.level], ['Trend', r.trend], ['Set pieces', r.set_pieces], ['Caveat', r.caveat]]
    .filter((n): n is [string, string] => Boolean(n[1]))

  return (
    <Reveal className="panel report-panel">
      <header className="viz-head">
        <p className="eyebrow">Scouting report</p>
        <h2 className="report-headline">{r.headline}</h2>
      </header>
      <p className="report-style">{r.style}</p>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            id="report-more" className="report-more"
            initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.45, ease: EASE }}
          >
            <div className="report-cols">
              <div>
                <h3 className="section-title">Stands out</h3>
                <ul className="report-list">
                  {r.stands_out.map((t) => <li key={t.label}><span className="report-label">{t.label}</span> {t.text}</li>)}
                </ul>
                {r.does_little.length > 0 && <>
                  <h3 className="section-title">Does little</h3>
                  <ul className="report-list">
                    {r.does_little.map((t) => <li key={t.label}><span className="report-label">{t.label}</span> {t.text}</li>)}
                  </ul>
                </>}
              </div>
              <div>
                <h3 className="section-title">Plays like</h3>
                <ul className="report-list">
                  {r.plays_like.map((p) => (
                    <li key={p.player_id}>
                      <Link to={`/player/${p.player_id}`} className="report-label link">{p.name}</Link> {p.text}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
            <dl className="report-notes">
              {notes.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
            </dl>
          </motion.div>
        )}
      </AnimatePresence>

      <button type="button" className="report-toggle" aria-expanded={open} aria-controls="report-more"
        onClick={() => setOpen((o) => !o)}>
        {open ? 'Show less' : 'Read the full report'}
      </button>
      {/* The page refreshes twice a week; a report stands until what it rests
          on changes. So it names the matches it was written from, not "this page". */}
      <p className="report-credit faint small">
        Written by an AI model from his last 15 matches up to {date(r.through)}, and checked against
        those numbers · {date(r.written)}
      </p>
    </Reveal>
  )
}
