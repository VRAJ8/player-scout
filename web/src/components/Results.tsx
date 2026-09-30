import type { Result, Similar } from '../api'
import { dash, league, num, ordinal } from '../format'

type Props = {
  data: Similar
  selected: number | null
  onCompare: (r: Result) => void
  onScout: (r: Result) => void
}

export function Results({ data, selected, onCompare, onScout }: Props) {
  const filtered = data.filters.length > 0
  return (
    <section className="panel results" aria-label="Similar players">
      <header>
        <h2>Plays most like {data.player.player}</h2>
        <p className="muted small">
          Similarity is style over the last 15 matches, within his role.
          {filtered && ` Of his 30 closest: ${data.filters.join(' and ')}.`}
        </p>
        {data.roles.length > 1 && (
          <p className="muted small">
            He plays {data.roles.join(' and ')}: the list mixes matches from each in proportion to his
            starts. Each similarity is on its own role’s scale.
          </p>
        )}
      </header>

      {data.empty_reason ? (
        <p className="empty">{data.empty_reason}</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {filtered && <th className="num" title="Rank among his 30 closest">#</th>}
                <th>Player</th>
                <th className="num">Age</th>
                <th>Similarity</th>
                <th className="num" title="Non-penalty xG per 90">npxG</th>
                <th className="num" title="Open-play xA per 90">xA</th>
                <th className="num" title="Set-piece chances per 100 deliveries (percentile among takers)">Set pieces</th>
                <th><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {data.results.map((r) => (
                <tr
                  key={r.player_id}
                  className={r.player_id === selected ? 'selected' : ''}
                  onClick={() => onCompare(r)}
                >
                  {filtered && <td className="num muted">{r.rank}</td>}
                  <td>
                    <button className="link" onClick={(e) => { e.stopPropagation(); onCompare(r) }}>
                      {r.player}
                    </button>
                    <span className="sub-line">
                      {r.team} · {league(r.league)}
                      <span className="role-tag" title={r.as !== r.role ? `A ${r.role}, matched as a ${r.as}` : undefined}>
                        {r.as !== r.role ? `${r.role} as ${r.as}` : r.role}
                      </span>
                    </span>
                  </td>
                  <td className="num">{r.age ?? dash}</td>
                  <td>
                    <span className="sim">
                      <span className="bar"><span className="bar-fill a" style={{ width: `${Math.max(0, r.similarity) * 100}%` }} /></span>
                      <span className="sim-num">{r.similarity.toFixed(2)}</span>
                    </span>
                  </td>
                  <td className="num">{num(r.npxg90)}</td>
                  <td className="num">{num(r.xa90)}</td>
                  <td className="num">
                    {r.sp_ch100 !== null ? (
                      <>
                        {num(r.sp_ch100, 1)} <span className="muted small">{ordinal(r.sp_pct ?? 0)}</span>
                      </>
                    ) : dash}
                  </td>
                  <td>
                    <button
                      className="ghost"
                      onClick={(e) => { e.stopPropagation(); onScout(r) }}
                      title={`Find players who play like ${r.player}`}
                    >
                      Scout
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data.notes.map((n) => <p key={n} className="note">Note: {n}</p>)}
    </section>
  )
}
