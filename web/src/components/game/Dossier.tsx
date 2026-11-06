// The scouting file with the name blacked out: one section per clue, each
// behind a redaction bar until enough guesses have gone.
import { motion } from 'motion/react'
import { useMemo, useState, type ReactNode } from 'react'
import { profile } from '../../data/hooks'
import type { Engine, PlayerRec } from '../../engine/engine'
import { league, num, ordinal, ROLE_NAMES } from '../../format'
import { CLUES, type ClueKey } from '../../game/daily'
import { EASE } from '../ease'
import { PlayerHeatmap } from '../viz/Heatmap'
import { Radar } from '../viz/Radar'

type Props = { engine: Engine; player: PlayerRec; open: number; reveal: boolean }

export function Dossier({ engine, player, open, reveal }: Props) {
  const groups = useMemo(() => profile(engine, player), [engine, player])
  const standouts = useMemo(
    () => groups.flatMap((g) => g.features).sort((a, b) => b.pct - a.pct).slice(0, 3),
    [groups],
  )
  const likes = useMemo(() => engine.find(player.player_id, 3), [engine, player])

  const body: Record<ClueKey, ReactNode> = {
    touches: <PlayerHeatmap id={player.player_id} name="the hidden player" />,
    role: (
      <p className="clue-big">
        {ROLE_NAMES[player.role] ?? player.role}
        {player.roles.length > 1 && <span className="muted small"> · also {player.roles.slice(1).join(', ')}</span>}
      </p>
    ),
    shape: <Radar axes={groups.map((g) => g.label)} series={[{ name: 'Hidden player', values: groups.map((g) => g.pct), tone: 'a' }]} />,
    standouts: (
      <ul className="clue-list">
        {standouts.map((f) => (
          <li key={f.key}><span>{f.label}</span><span className="num muted">{ordinal(Math.round(f.pct * 100))}</span></li>
        ))}
      </ul>
    ),
    league: <p className="clue-big">{league(player.league)}{player.age != null && <span className="muted small"> · age {player.age}</span>}</p>,
    output: (
      <p className="clue-big num">
        {num(player.npxg90)} <span className="muted small">npxG</span> · {num(player.xa90)} <span className="muted small">open-play xA</span>
      </p>
    ),
    likes: <p className="clue-big">{likes.map((h) => h.player).join(', ')}</p>,
    club: <p className="clue-big">{player.team}</p>,
  }

  return (
    <div className="dossier">
      <div className="dossier-head">
        <span className="dossier-label">Subject</span>
        {reveal
          ? <motion.strong className="dossier-name" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.6 }}>{player.player}</motion.strong>
          : <span className="redact" role="img" aria-label="Name hidden" />}
      </div>
      {CLUES.map((c, i) => (
        <Clue key={c.key} title={c.title} open={i < open} after={i}>{body[c.key]}</Clue>
      ))}
    </div>
  )
}

function Clue({ title, open, after, children }: { title: string; open: boolean; after: number; children: ReactNode }) {
  // The bar only pulls away from a clue that unseals as you watch, not one
  // that was already open when the page loaded.
  const [sealedAtFirst] = useState(!open)
  return (
    <section className="clue">
      <h2 className="clue-title">{title}</h2>
      {open ? (
        <div className="clue-body">
          {children}
          {sealedAtFirst && (
            <motion.span className="clue-wipe" aria-hidden="true" initial={{ scaleX: 1 }} animate={{ scaleX: 0 }}
              transition={{ duration: 0.8, ease: EASE, delay: 0.15 }} />
          )}
        </div>
      ) : (
        <p className="clue-sealed">
          <span className="redact short" aria-hidden="true" />
          <span className="faint small">Unseals after guess {after}</span>
        </p>
      )}
    </section>
  )
}
