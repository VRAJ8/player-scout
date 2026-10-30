// On-ball value: what his actions on the ball add to his team's chance of
// scoring (attacking VAEP, scout/values.py), as a percentile within his role
// over his last 38 matches, with what it's made of. Shown in either view: it
// holds up over a season, not over 15 matches, so it always uses 38.
import { PARTS, useValue } from '../data/values'
import { date, ROLE_NAMES } from '../format'
import { Bar } from './fx'

const signed = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(2)}`

export function OnBallValue({ id }: { id: number }) {
  const s = useValue(id)
  if (s.status === 'loading' || s.status === 'off') return null
  if (s.status === 'none') {
    return (
      <section className="value" aria-label="On-ball value">
        <h3 className="section-title">On-ball value</h3>
        <p className="muted small">Needs 900+ minutes and 10+ starts in his last {s.window} matches.</p>
      </section>
    )
  }
  const v = s.value
  const role = (ROLE_NAMES[v.role] ?? v.role).toLowerCase()
  return (
    <section className="value" aria-label="On-ball value">
      <h3 className="section-title">
        On-ball value <span className="small">percentile within {role}s, last {s.window} matches</span>
      </h3>
      <div className="profile-row value-row">
        <span className="profile-label">Value added</span>
        <Bar value={v.pct / 100} delay={0.2} />
        <span className="profile-num num">{v.pct}</span>
      </div>
      <p className="value-line">
        <strong className="num">{signed(v.per90)}</strong> per 90
        <span className="faint"> · {role} median {signed(v.median)}</span>
      </p>
      <ul className="value-parts">
        {s.parts.map((k, i) => (
          <li key={k}>
            <span className="muted">{PARTS[k] ?? k}</span>
            <span className={`num${v.parts[i] < 0 ? ' neg' : ''}`}>{signed(v.parts[i])}</span>
          </li>
        ))}
      </ul>
      <p className="faint small value-note">
        How much his actions on the ball raise his team’s chance of scoring in the next few moves, net of
        the ball he gives away; shots count at their xG. Open play, his last {s.window} matches up
        to {date(s.through)}. It can’t see runs without the ball, so read a striker’s beside his npxG.
      </p>
    </section>
  )
}
