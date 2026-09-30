import { useState } from 'react'
import type { Bucket, Summary } from '../api'
import { dash, league, num, ordinal, ROLE_NAMES } from '../format'

export function PlayerPanel({ player, roles, profile }: {
  player: Summary; roles: string[]; profile: Bucket[] | null
}) {
  return (
    <section className="panel player" aria-label={`${player.player} profile`}>
      <header className="player-head">
        <h2>{player.player}</h2>
        <p className="muted">
          {player.team} · {league(player.league)} · {ROLE_NAMES[player.role] ?? player.role}
          {roles.length > 1 && ` (also ${roles.slice(1).join(', ')})`}
          {player.age !== null && ` · ${player.age}`}
        </p>
        <p className="muted small">
          {num(player.minutes, 0)} minutes in his last {player.matches_in_window ?? dash} matches
        </p>
      </header>

      <div className="tiles">
        <Tile label="npxG / 90" value={num(player.npxg90)} />
        <Tile label="Open-play xA / 90" value={num(player.xa90)} />
        <Tile
          label="Set pieces"
          value={player.sp_ch100 !== null ? `${num(player.sp_ch100, 1)}` : dash}
          detail={
            player.sp_pct !== null
              ? `chances per 100 deliveries · ${ordinal(player.sp_pct)} pct`
              : `${num(player.sp_90, 1)} deliveries / 90 · not rated`
          }
        />
      </div>

      <h3 className="section-title">Style profile <span className="muted small">percentile within {player.role}</span></h3>
      {profile ? <Profile buckets={profile} /> : <p className="muted">Loading…</p>}
    </section>
  )
}

function Tile({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {detail && <span className="tile-detail">{detail}</span>}
    </div>
  )
}

function Profile({ buckets }: { buckets: Bucket[] }) {
  const [open, setOpen] = useState<string | null>(null)
  return (
    <ul className="profile">
      {buckets.map((b) => (
        <li key={b.bucket}>
          <button
            className="profile-row"
            aria-expanded={open === b.bucket}
            onClick={() => setOpen(open === b.bucket ? null : b.bucket)}
          >
            <span className="profile-label">{b.label}</span>
            <Bar value={b.pct} />
            <span className="profile-num">{Math.round(b.pct * 100)}</span>
          </button>
          {open === b.bucket && (
            <ul className="profile-features">
              {b.features.map((f) => (
                <li key={f.feature} className="profile-row sub">
                  <span className="profile-label">{f.label}</span>
                  <Bar value={f.pct} />
                  <span className="profile-num">{Math.round(f.pct * 100)}</span>
                </li>
              ))}
            </ul>
          )}
        </li>
      ))}
    </ul>
  )
}

export function Bar({ value, tone = 'a' }: { value: number; tone?: 'a' | 'b' }) {
  return (
    <span className="bar" aria-hidden="true">
      <span className={`bar-fill ${tone}`} style={{ width: `${Math.max(2, value * 100)}%` }} />
    </span>
  )
}
