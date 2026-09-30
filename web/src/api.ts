// Typed client for the FastAPI backend (api/main.py).

export type Summary = {
  player_id: number
  player: string
  team: string
  league: string
  role: string
  age: number | null
  minutes: number | null
  matches_in_window: number | null
  npxg90: number | null
  xa90: number | null
  sp_90: number | null
  sp_ch100: number | null
  sp_pct: number | null
}

export type Result = Summary & { similarity: number; rank?: number }

export type Similar = {
  player: Summary
  results: Result[]
  filters: string[]
  empty_reason: string | null
  notes: string[]
}

export type Bucket = {
  bucket: string
  label: string
  pct: number
  features: { feature: string; label: string; pct: number }[]
}

export type Profile = { player: Summary; profile: Bucket[] }

export type CompareFeature = {
  feature: string
  label: string
  bucket: string
  bucket_label: string
  pct_a: number
  pct_b: number
  gap: number
}

export type Comparison = {
  a: Summary
  b: Summary
  similarity: number | null
  features: CompareFeature[]
}

export type Meta = {
  players: number
  leagues: string[]
  seasons: string[]
  matches: number
  latest_match: string | null
  window: number
  features: number
}

export type SearchFilters = {
  n: number
  maxAge: number | null
  setPieces: number | null
  level: number | null
}

async function get<T>(path: string, params: Record<string, string | number | null> = {}): Promise<T> {
  const query = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== '') query.set(k, String(v))
  const url = query.size ? `${path}?${query}` : path
  let res: Response
  try {
    res = await fetch(url)
  } catch {
    throw new Error('Can’t reach the API. Is it running? (uvicorn api.main:app)')
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail && typeof body.detail === 'string' ? body.detail : `${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  meta: () => get<Meta>('/api/meta'),
  players: (q: string) => get<Summary[]>('/api/players', { q, limit: 10 }),
  profile: (id: number) => get<Profile>(`/api/players/${id}`),
  similar: (id: number, f: SearchFilters) =>
    get<Similar>(`/api/players/${id}/similar`, {
      n: f.n,
      max_age: f.maxAge,
      set_pieces: f.setPieces,
      level: f.level,
    }),
  compare: (a: number, b: number) => get<Comparison>('/api/compare', { a, b }),
}
