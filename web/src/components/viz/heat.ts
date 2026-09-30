// The heat layer of a touch map as an image: the exported grid, smoothed and
// upsampled on a small canvas. Shared by the player heatmap and the landing
// page's story.
import type { TouchMap } from '../../data/touches'

export type Tone = 'a' | 'b'
type Stop = [number, [number, number, number, number]]

// intensity -> rgba; transparent where he never goes
const RAMPS: Record<Tone, Stop[]> = {
  a: [[0, [10, 40, 30, 0]], [0.16, [20, 95, 72, 0.32]], [0.42, [38, 185, 128, 0.66]], [0.72, [60, 240, 160, 0.9]], [1, [226, 255, 204, 0.97]]],
  b: [[0, [48, 28, 6, 0]], [0.16, [115, 72, 20, 0.32]], [0.42, [222, 140, 40, 0.66]], [0.72, [255, 181, 71, 0.9]], [1, [255, 242, 208, 0.97]]],
}
const W = 210, H = 136 // 2 px per metre

function ramp(stops: Stop[], v: number): [number, number, number, number] {
  let i = 1
  while (i < stops.length - 1 && v > stops[i][0]) i++
  const [t0, c0] = stops[i - 1], [t1, c1] = stops[i]
  const f = Math.min(1, Math.max(0, (v - t0) / (t1 - t0)))
  return [0, 1, 2, 3].map((k) => c0[k] + (c1[k] - c0[k]) * f) as [number, number, number, number]
}

/** The heat as a PNG data URL: blur the grid a little, then bilinear up to W x H. */
export function heatImage(m: TouchMap, tone: Tone): string {
  const { cols, rows, cells } = m
  const smooth = new Float32Array(cols * rows)
  const k = [1, 2, 1]
  let top = 0
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let sum = 0, wsum = 0
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const rr = r + dr, cc = c + dc
          if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue
          const w = k[dr + 1] * k[dc + 1]
          sum += cells[rr * cols + cc] * w
          wsum += w
        }
      }
      const v = sum / wsum
      smooth[r * cols + c] = v
      if (v > top) top = v
    }
  }
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')!
  const img = ctx.createImageData(W, H)
  const stops = RAMPS[tone]
  const at = (r: number, c: number) => smooth[Math.min(rows - 1, Math.max(0, r)) * cols + Math.min(cols - 1, Math.max(0, c))]
  for (let py = 0; py < H; py++) {
    const gy = ((py + 0.5) / H) * rows - 0.5, r0 = Math.floor(gy), fy = gy - r0
    for (let px = 0; px < W; px++) {
      const gx = ((px + 0.5) / W) * cols - 0.5, c0 = Math.floor(gx), fx = gx - c0
      const v = (at(r0, c0) * (1 - fx) + at(r0, c0 + 1) * fx) * (1 - fy) + (at(r0 + 1, c0) * (1 - fx) + at(r0 + 1, c0 + 1) * fx) * fy
      const [R, G, B, A] = ramp(stops, top ? Math.pow(v / top, 0.8) : 0)
      const o = (py * W + px) * 4
      img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = A * 255
    }
  }
  ctx.putImageData(img, 0, 0)
  return canvas.toDataURL()
}
