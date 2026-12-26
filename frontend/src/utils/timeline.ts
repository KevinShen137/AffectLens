export function nearestPoint<T extends { t: number }>(points: readonly T[], t: number): T | null {
  if (!points.length) return null
  let lo = 0
  let hi = points.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (points[mid].t < t) lo = mid + 1
    else hi = mid
  }
  if (lo && t - points[lo - 1].t <= points[lo].t - t) return points[lo - 1]
  return points[lo]
}

// Keep extrema in each chronological bin, including short stress peaks.
export function chartSamples<T extends { stress_score: number; cognitive_load_score: number; valence: number }>(
  points: readonly T[], limit = 1200,
): readonly T[] {
  if (points.length <= limit) return points
  const kept = new Set([0, points.length - 1])
  const stride = Math.ceil(points.length / Math.max(1, Math.floor((limit - 2) / 6)))
  for (let i = 0; i < points.length; i += stride) {
    for (const key of ['stress_score', 'cognitive_load_score', 'valence'] as const) {
      let min = i, max = i
      for (let j = i + 1; j < Math.min(points.length, i + stride); j++) {
        if (points[j][key] < points[min][key]) min = j
        if (points[j][key] > points[max][key]) max = j
      }
      kept.add(min).add(max)
    }
  }
  return [...kept].sort((a, b) => a - b).map(i => points[i])
}
