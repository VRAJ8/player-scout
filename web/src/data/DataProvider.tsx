// The static bundle (scripts/export_site.py -> /data/*.json), loaded once.
// meta.json is tiny and comes first so the landing page can show real numbers
// straight away; players + vectors (~2 MB, ~500 kB gzipped) follow, then the
// engine is built.
import { useEffect, useState, type ReactNode } from 'react'
import { Engine, type BundleMeta, type PlayerRec } from '../engine/engine'
import { DataContext, type State } from './context'

async function json<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new Error(`${path}: ${res.status} ${res.statusText}`)
  return res.json() as Promise<T>
}

export function DataProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>({ status: 'loading', meta: null, stage: 'Loading the league' })

  useEffect(() => {
    let live = true
    ;(async () => {
      try {
        const meta = await json<BundleMeta>('/data/meta.json')
        if (!live) return
        setState({ status: 'loading', meta, stage: `Loading ${meta.players.toLocaleString()} players` })
        const [players, vectors] = await Promise.all([
          json<PlayerRec[]>('/data/players.json'),
          json<[number, string, number, boolean, number[]][]>('/data/vectors.json'),
        ])
        if (!live) return
        const engine = new Engine({ meta, players, vectors })
        setState({ status: 'ready', meta, engine })
      } catch (e) {
        if (live) setState((s) => ({ status: 'error', meta: s.meta, error: (e as Error).message }))
      }
    })()
    return () => { live = false }
  }, [])

  return <DataContext.Provider value={state}>{children}</DataContext.Provider>
}

