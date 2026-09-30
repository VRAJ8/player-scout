// The data context: the static bundle's loading state, shared app-wide.
import { createContext } from 'react'
import type { BundleMeta, Engine } from '../engine/engine'

export type State =
  | { status: 'loading'; meta: BundleMeta | null; stage: string }
  | { status: 'ready'; meta: BundleMeta; engine: Engine }
  | { status: 'error'; meta: BundleMeta | null; error: string }

export const DataContext = createContext<State>({ status: 'loading', meta: null, stage: 'Starting' })
