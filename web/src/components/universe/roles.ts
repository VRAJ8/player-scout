// One colour per role, tuned to read on the near-black background and to stay
// apart from each other (and from the site's green, which marks selection).
export const ROLE_COLORS: Record<string, string> = {
  ST: '#ff5f5f',
  W: '#ff9d42',
  AM: '#ffd84d',
  WM: '#ff85c0',
  CM: '#d27cff',
  DM: '#9a8cff',
  FB: '#35d3ee',
  CB: '#4f8dff',
}

// Attack to defence, the order the map lays itself out in.
export const ROLE_ORDER = ['ST', 'W', 'AM', 'WM', 'CM', 'DM', 'FB', 'CB']

export const ROLE_PLURAL: Record<string, string> = {
  ST: 'Strikers', W: 'Wingers', AM: 'No. 10s', WM: 'Wide mids',
  CM: 'Central mids', DM: 'Holding mids', FB: 'Full-backs', CB: 'Centre-backs',
}
