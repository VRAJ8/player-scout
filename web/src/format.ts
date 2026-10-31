// Display helpers. The API sends null for "not measured" (e.g. no set-piece
// rating below 30 deliveries); show that as a dash, never as zero.

export const dash = '–'

export function num(v: number | null | undefined, digits = 2): string {
  return v === null || v === undefined ? dash : v.toFixed(digits)
}

export function pct(v: number | null | undefined): string {
  return v === null || v === undefined ? dash : `${Math.round(v * 100)}`
}

/** +0.28, −0.09: a signed figure, with a real minus sign. */
export function signed(v: number, digits = 2): string {
  return `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`
}

export function ordinal(n: number): string {
  const s = ['th', 'st', 'nd', 'rd'], v = n % 100
  return n + (s[(v - 20) % 10] || s[v] || s[0])
}

export const ROLE_NAMES: Record<string, string> = {
  CB: 'Centre-back', FB: 'Full-back', DM: 'Defensive midfielder', CM: 'Central midfielder',
  WM: 'Wide midfielder', AM: 'Attacking midfielder', W: 'Winger', ST: 'Striker',
}

export function league(l: string): string {
  return l.replace(/^[A-Z]{3}-/, '')
}

export function date(iso: string | null): string {
  if (!iso) return dash
  return new Date(iso + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}

/** "2425" -> "2024/25" */
export function seasonName(s: string): string {
  return `20${s.slice(0, 2)}/${s.slice(2)}`
}
