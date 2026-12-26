/** Token values for canvas and SVG, where CSS variables are awkward. Keep in sync with styles/index.css. */
export const PALETTE = {
  now: '#ffffff',
  act: '#dfe8eb',
  ink: '#e9edee',
  dim: '#9ba7ad',
  mute: '#849097',
  line: '#2f373d',
  line2: '#485259',
  panel: '#1b2024',
  crit: '#ee7a6e',
  warn: '#dd9f55',
  ok: '#66ba91',
  info: '#74aee0',
  alt: '#ab97d6',
} as const

export const HUD_FONT = '"B612", "PingFang SC", sans-serif'

/** Strokes the four corners of a box, leaving the subject's face unobstructed. */
export function strokeReticle(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number) {
  const s = Math.max(8, Math.min(w, h) * 0.2)
  ctx.beginPath()
  for (const [cx, cy, dx, dy] of [
    [x, y, 1, 1],
    [x + w, y, -1, 1],
    [x + w, y + h, -1, -1],
    [x, y + h, 1, -1],
  ]) {
    ctx.moveTo(cx + dx * s, cy)
    ctx.lineTo(cx, cy)
    ctx.lineTo(cx, cy + dy * s)
  }
  ctx.stroke()
}
