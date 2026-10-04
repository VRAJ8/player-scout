// The season view (scripts/export_site.py -> /data/season/*.json): the same
// index on each player's last 38 matches, with a season's floors. Loaded the
// first time a player page switches timeframe, then kept.
import { useEffect, useState } from 'react'
import { Engine, type Bundle } from '../engine/engine'

let pending: Promise<Engine> | null = null

async function json<T>(name: string): Promise<T> {
  const res = await fetch(`/data/season/${name}.json`)
  if (!res.ok) throw new Error(`season ${name}: HTTP ${res.status}`)
  return res.json() as Promise<T>
}

function load(): Promise<Engine> {
  pending ??= Promise.all([json<Bundle['meta']>('meta'), json<Bundle['players']>('players'), json<Bundle['vectors']>('vectors')])
    .then(([meta, players, vectors]) => new Engine({ meta, players, vectors }))
    .catch((e) => {
      pending = null // let the next try load it again
      throw e
    })
  return pending
}

export type SeasonState = { status: 'off' } | { status: 'loading' } | { status: 'error' } | { status: 'ready'; engine: Engine }

/** The season engine once `on` -- nothing is fetched until then. */
export function useSeasonEngine(on: boolean): SeasonState {
  const [engine, setEngine] = useState<Engine | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!on || engine) return
    let live = true
    load().then((e) => live && setEngine(e), () => live && setFailed(true))
    return () => { live = false }
  }, [on, engine])
  if (!on) return { status: 'off' }
  if (engine) return { status: 'ready', engine }
  return failed ? { status: 'error' } : { status: 'loading' }
}
