// Season by season: each completed season's profile -- built on that season
// alone, ranked against that season's players -- beside his last 15 matches,
// the window the search uses. Trait cells are shaded by percentile; the
// header line names his biggest change since his first profiled season.
import { motion } from 'motion/react'
import { useMemo, type CSSProperties } from 'react'
import { Link } from 'react-router'
import { profile } from '../data/hooks'
import { useSeasons, type Season } from '../data/seasons'
import type { Engine, PlayerRec } from '../engine/engine'
import { dash, league, num, ordinal, seasonName } from '../format'
import { EASE } from './ease'

type Column = {
  key: string
  title: string
  sub: string
  team: string
  league: string
  role: string | null
  minutes: number | null
  apps: number | null
  groups: (number | null)[] | null
  npxg90: number | null
  xa90: number | null
  like: { player: string; id: number; sim: number } | null
  self: { rank: number; pool: number } | null
  previous?: string
}

export function SeasonBySeason({ engine, player }: { engine: Engine; player: PlayerRec }) {
  const state = useSeasons(player.player_id)
  // his closest match now, unfiltered: the page's list may carry filters
  const best = useMemo(() => {
    const [top] = engine.find(player.player_id, 1)
    return top ? { player: top.player, id: top.player_id, sim: top.similarity } : null
  }, [engine, player])
  const labels = useMemo(() => {
    const out: Record<string, string> = {}
    for (const f of engine.meta.features) out[f.bucket] = f.bucket_label
    return out
  }, [engine])

  if (state.status === 'loading') return <div className="skeleton seasons-skeleton" />
  if (state.status === 'error') return <p className="muted small">The season-by-season data didn’t load.</p>
  const { buckets, minMinutes, minStarts, rows } = state.data
  if (!rows.length) {
    return <p className="muted small">No completed season in Europe’s top five leagues since 2023/24, the first in the data: nothing to compare yet.</p>
  }

  const now = profile(engine, player)
  const nowGroups = buckets.map((b) => {
    const g = now.find((x) => x.bucket === b)
    return g ? Math.round(g.pct * 100) : null
  })
  const cols: Column[] = [
    ...rows.map((r: Season, i): Column => ({
      key: r.season, title: seasonName(r.season), sub: 'whole season',
      team: r.team, league: r.league, role: r.role, minutes: r.minutes, apps: r.apps,
      groups: r.groups, npxg90: r.npxg90, xa90: r.xa90, like: r.like, self: r.self,
      previous: i > 0 ? rows[i - 1].season : undefined,
    })),
    {
      key: 'now', title: 'Now', sub: `last ${player.matches_in_window ?? 15} matches`,
      team: player.team, league: player.league, role: player.role, minutes: player.minutes,
      apps: player.matches_in_window, groups: nowGroups, npxg90: player.npxg90, xa90: player.xa90,
      like: best, self: null,
    },
  ]

  // His biggest change between whole seasons in the same role: his first
  // and his latest. Percentiles are within role, so another role's aren't
  // comparable, and 15 matches are noisier than a season.
  const profiled = cols.filter((c) => c.groups && c.key !== 'now')
  const last = profiled[profiled.length - 1]
  const first = profiled.find((c) => c.role === last?.role)
  let shift: { label: string; from: number; to: number } | null = null
  for (let i = 0; first && last && first !== last && i < buckets.length; i++) {
    const a = first.groups![i], z = last.groups![i]
    if (a == null || z == null) continue
    if (!shift || Math.abs(z - a) > Math.abs(shift.to - shift.from)) shift = { label: labels[buckets[i]] ?? buckets[i], from: a, to: z }
  }

  const link = (like: Column['like']) => {
    if (!like) return dash
    const name = engine.players.has(like.id) ? <Link to={`/player/${like.id}`}>{like.player}</Link> : like.player
    return <>{name}<small className="num">{like.sim.toFixed(2)}</small></>
  }
  const rowMotion = (i: number) => ({
    initial: { opacity: 0, y: 8 },
    whileInView: { opacity: 1, y: 0 },
    viewport: { once: true, margin: '-5% 0px' },
    transition: { duration: 0.5, ease: EASE, delay: 0.04 * i },
  })

  return (
    <>
      <p className="muted small">
        Each completed season on its own: every league match he played, ranked against that season’s players
        ({minMinutes}+ minutes and {minStarts}+ starts to be profiled). The last column is the window the search uses.
        {shift && first && last && <> Biggest change from {first.title} to {last.title}: <b className="seasons-shift">{shift.label.toLowerCase()}, {shift.from} → {shift.to}</b>.</>}
      </p>
      <div className="seasons-scroll">
        <table className="seasons">
          <thead>
            <tr>
              <th scope="col"><span className="sr-only">Season</span></th>
              {cols.map((c) => (
                <th scope="col" key={c.key} className={c.key === 'now' ? 'now' : undefined}>
                  {c.title}<small>{c.sub}</small>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <motion.tr {...rowMotion(0)}>
              <th scope="row">Club</th>
              {cols.map((c) => <td key={c.key} className="seasons-club">{c.team}<small>{league(c.league)}</small></td>)}
            </motion.tr>
            <motion.tr {...rowMotion(1)}>
              <th scope="row">Role · minutes</th>
              {cols.map((c) => (
                <td key={c.key}>
                  {c.role ?? dash}<small className="num">{c.minutes?.toLocaleString() ?? dash} min · {c.apps ?? dash} {c.key === 'now' ? 'matches' : 'apps'}</small>
                </td>
              ))}
            </motion.tr>
            {buckets.map((b, i) => (
              <motion.tr key={b} className="seasons-trait" {...rowMotion(2 + i)}>
                <th scope="row">{labels[b] ?? b}</th>
                {cols.map((c) => {
                  const v = c.groups?.[i] ?? null
                  return (
                    <td key={c.key}>
                      {v == null
                        ? <span className="seasons-cell empty" title={`under ${minMinutes} minutes or ${minStarts} starts`}>{dash}</span>
                        : <span className="seasons-cell num" style={{ '--p': v / 100 } as CSSProperties}>{v}</span>}
                    </td>
                  )
                })}
              </motion.tr>
            ))}
            <motion.tr {...rowMotion(11)}>
              <th scope="row">npxG / 90</th>
              {cols.map((c) => <td key={c.key} className="num">{num(c.npxg90)}</td>)}
            </motion.tr>
            <motion.tr {...rowMotion(12)}>
              <th scope="row">Open-play xA / 90</th>
              {cols.map((c) => <td key={c.key} className="num">{num(c.xa90)}</td>)}
            </motion.tr>
            <motion.tr {...rowMotion(13)}>
              <th scope="row">Played most like</th>
              {cols.map((c) => <td key={c.key} className="seasons-like">{c.role ? link(c.like) : dash}</td>)}
            </motion.tr>
            <motion.tr {...rowMotion(14)}>
              <th scope="row">His season before <small>where it ranks, of all in his role</small></th>
              {cols.map((c) => (
                <td key={c.key}>
                  {c.self
                    ? <>{ordinal(c.self.rank)}<small>of {c.self.pool} · {seasonName(c.previous!)}</small></>
                    : dash}
                </td>
              ))}
            </motion.tr>
          </tbody>
        </table>
      </div>
    </>
  )
}
