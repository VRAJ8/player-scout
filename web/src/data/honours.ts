// Honours the match data can't show, kept by hand: each with its date and a
// source, and checked before it goes in. Keyed by WhoScored player_id.
export type Honour = {
  title: string
  year: number
  /** one line for the tooltip and screen readers */
  note: string
  source: string
}

export const HONOURS: Record<number, Honour> = {
  83532: {
    title: 'Ballon d’Or',
    year: 2026,
    note: 'Ballon d’Or 2026, crowned at the London Palladium on 26 Oct: the first Englishman to win it since Michael Owen in 2001.',
    source: 'https://www.wunc.org/2026-10-27/harry-kane-becomes-first-englishman-in-25-years-to-win-ballon-dor',
  },
}
