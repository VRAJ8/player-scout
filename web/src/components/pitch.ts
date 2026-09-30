/** A football pitch's markings, in metres on a 105 x 68 pitch. */
export const PITCH_LINES = [
  'M0,0 H105 V68 H0 Z',                          // touchlines and goal lines
  'M52.5,0 V68',                                 // halfway line
  'M52.5,24.85 a9.15,9.15 0 1,0 0.001,0',        // centre circle
  'M0,13.84 H16.5 V54.16 H0',                    // left penalty area
  'M105,13.84 H88.5 V54.16 H105',                // right penalty area
  'M0,24.84 H5.5 V43.16 H0',                     // left six-yard box
  'M105,24.84 H99.5 V43.16 H105',                // right six-yard box
  'M16.5,26.69 a9.15,9.15 0 0,1 0,14.62',        // left D
  'M88.5,26.69 a9.15,9.15 0 0,0 0,14.62',        // right D
]
