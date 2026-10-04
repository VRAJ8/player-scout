// Scouting reports (scripts/scouting_reports.py -> scripts/export_site.py):
// only the ones that passed the checks in code and the judge are exported.
// Loaded the first time a player page asks, then kept. Most players have none.
import { useEffect, useState } from 'react'

export type Report = {
  headline: string
  style: string
  stands_out: { label: string; text: string }[]
  does_little: { label: string; text: string }[]
  plays_like: { player_id: number; name: string; text: string }[]
  level: string
  trend: string | null
  set_pieces: string | null
  caveat: string | null
  /** when it was written, and the last match in the data it was written from (ISO dates) */
  written: string
  through: string
}

let pending: Promise<Record<string, Report>> | null = null

function load() {
  // No reports.json (an export from before reports) comes back as the site's
  // index.html, which isn't JSON: that, like a failed fetch, means no reports.
  pending ??= fetch('/data/reports.json')
    .then((r) => (r.ok ? (r.json() as Promise<Record<string, Report>>) : {}))
    .catch(() => ({}))
  return pending
}

export type ReportState = { status: 'loading' } | { status: 'none' } | { status: 'ready'; report: Report }

export function useReport(id: number): ReportState {
  const [doc, setDoc] = useState<Record<string, Report> | null>(null)
  useEffect(() => {
    let live = true
    load().then((d) => live && setDoc(d))
    return () => { live = false }
  }, [])
  if (!doc) return { status: 'loading' }
  const report = doc[String(id)]
  return report ? { status: 'ready', report } : { status: 'none' }
}
