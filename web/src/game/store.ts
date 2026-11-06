// A viewer's games, kept in their browser: guesses survive a reload and the
// streak builds up. Storage can be missing or blocked (a private window), so
// every read and write is guarded and the game plays on without it.

/** file number -> the guesses so far; `won` is set once the file is finished */
export type Saved = Record<number, { ids: number[]; won?: boolean }>

const KEY = 'blind-scout-v1'

export function load(): Saved {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '{}') as Saved
  } catch {
    return {}
  }
}

export function save(saved: Saved): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(saved))
  } catch {
    // nothing to do: this game just won't be remembered
  }
}

/** Files won in a row, up to today. Today's file not played yet doesn't break
 * it; losing today's does. */
export function streak(saved: Saved, today: number): number {
  if (saved[today]?.won === false) return 0
  let n = saved[today]?.won ? today : today - 1
  let count = 0
  while (saved[n]?.won) {
    count++
    n--
  }
  return count
}
