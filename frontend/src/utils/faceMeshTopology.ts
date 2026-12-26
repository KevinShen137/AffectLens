/**
 * Official MediaPipe 478-Point Face Mesh Anatomical Contour Loops & Structural Ribs
 * Used to render a crisp biometric wireframe HUD when the user toggles "478网格".
 */

// Closed face oval contour
export const FACE_OVAL: number[] = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
]

// Left & right eye contours (closed)
export const LEFT_EYE: number[] = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33,
]
export const RIGHT_EYE: number[] = [
  263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263,
]

// Left & right eyebrow contours (open polylines)
export const LEFT_EYEBROW: number[] = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
export const RIGHT_EYEBROW: number[] = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]

// Outer & inner lips (closed)
export const LIPS_OUTER: number[] = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61,
]
export const LIPS_INNER: number[] = [
  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78,
]

// Nose bridge, wings & nasolabial / zygomatic biometric ribs (highlights AU6 cheek & AU9 nose wrinkle!)
export const NOSE_BRIDGE: number[] = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
export const NOSE_WINGS: number[] = [98, 97, 2, 326, 327]
export const CHEEK_RIB_LEFT: number[] = [234, 116, 117, 118, 119, 120, 121, 128, 195]
export const CHEEK_RIB_RIGHT: number[] = [454, 345, 346, 347, 348, 349, 350, 357, 195]
export const NASOLABIAL_LEFT: number[] = [98, 203, 206, 216, 212, 202, 57, 61]
export const NASOLABIAL_RIGHT: number[] = [327, 423, 426, 436, 432, 422, 287, 291]
export const FOREHEAD_RIB: number[] = [70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300]
export const MIDLINE_AXIS: number[] = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 13, 14, 17, 18, 200, 199, 175, 152]

// Iris loops (indices 468..477 when 478 points are present)
export const LEFT_IRIS: number[] = [469, 470, 471, 472, 469]
export const RIGHT_IRIS: number[] = [474, 475, 476, 477, 474]

export const PRIMARY_CONTOURS: number[][] = [
  FACE_OVAL,
  LEFT_EYE,
  RIGHT_EYE,
  LEFT_EYEBROW,
  RIGHT_EYEBROW,
  LIPS_OUTER,
  LIPS_INNER,
  NOSE_BRIDGE,
  NOSE_WINGS,
]

export const SECONDARY_RIBS: number[][] = [
  CHEEK_RIB_LEFT,
  CHEEK_RIB_RIGHT,
  NASOLABIAL_LEFT,
  NASOLABIAL_RIGHT,
  FOREHEAD_RIB,
  MIDLINE_AXIS,
]

export function drawDenseFaceMesh478(
  ctx: CanvasRenderingContext2D,
  pts: number[],
  scale: number,
  ox: number,
  oy: number,
  rw: number,
  rh: number,
  accentColor: string,
  isFocused: boolean,
): void {
  const nPts = Math.floor(pts.length / 2)
  if (nPts < 468) return
  const inv = 1 / (scale || 10000)

  const px = (idx: number) => ox + pts[idx * 2] * inv * rw
  const py = (idx: number) => oy + pts[idx * 2 + 1] * inv * rh

  const tracePath = (indices: number[]) => {
    let started = false
    ctx.beginPath()
    for (const idx of indices) {
      if (idx >= nPts) continue
      const x = px(idx)
      const y = py(idx)
      if (!started) {
        ctx.moveTo(x, y)
        started = true
      } else {
        ctx.lineTo(x, y)
      }
    }
    ctx.stroke()
  }

  ctx.save()

  // 1. Secondary muscle/biometric structural ribs (subtle thin telemetry lines)
  ctx.strokeStyle = isFocused ? 'rgba(99, 179, 237, 0.34)' : 'rgba(155, 167, 173, 0.18)'
  ctx.lineWidth = 0.85
  for (const rib of SECONDARY_RIBS) tracePath(rib)

  // 2. Primary anatomical contours (eyes, brows, lips, nose, oval)
  ctx.strokeStyle = isFocused ? 'rgba(233, 237, 238, 0.62)' : 'rgba(155, 167, 173, 0.32)'
  ctx.lineWidth = isFocused ? 1.15 : 0.85
  for (const loop of PRIMARY_CONTOURS) tracePath(loop)

  // 3. Iris rings (accented)
  if (nPts >= 478) {
    ctx.strokeStyle = accentColor
    ctx.lineWidth = 1.25
    tracePath(LEFT_IRIS)
    tracePath(RIGHT_IRIS)
  }

  // 4. All 478 dense 3D mesh vertices (crisp micro-dots)
  ctx.fillStyle = isFocused ? 'rgba(233, 237, 238, 0.78)' : 'rgba(155, 167, 173, 0.42)'
  const r = isFocused ? 0.95 : 0.75
  for (let i = 0; i < nPts; i++) {
    const x = ox + pts[i * 2] * inv * rw
    const y = oy + pts[i * 2 + 1] * inv * rh
    ctx.fillRect(x - r * 0.5, y - r * 0.5, r, r)
  }

  ctx.restore()
}
