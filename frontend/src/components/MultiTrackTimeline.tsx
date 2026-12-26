import React, { useEffect, useMemo, useRef } from 'react'
import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { MicroExpressionEvent, PersonSummary, UtteranceAnalysis } from '../types/analysis'
import { EMOTION_META, congruenceBadge, formatTime } from '../utils/format'
import { PALETTE } from '../utils/palette'
import { chartSamples, nearestPoint } from '../utils/timeline'

const GUTTER = 'w-[116px] shrink-0 border-r border-line px-3'

const tooltipStyle = {
  backgroundColor: PALETTE.panel,
  border: `1px solid ${PALETTE.line2}`,
  borderRadius: 3,
  padding: '6px 10px',
  fontSize: 11,
  lineHeight: '16px',
}

/** Picks a round tick interval that yields at most eight divisions. */
function rulerTicks(dur: number): number[] {
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].find((s) => dur / s <= 8) ?? dur / 8
  const out: number[] = []
  for (let t = 0; t <= dur; t += step) out.push(t)
  return out
}

interface Props {
  person: PersonSummary | null
  utterances: UtteranceAnalysis[]
  microExpressions: MicroExpressionEvent[]
  durationSec: number
  currentTime: number
  onSeek: (t: number) => void
}

export const MultiTrackTimeline: React.FC<Props> = ({
  person,
  utterances,
  microExpressions,
  durationSec,
  currentTime,
  onSeek,
}) => {
  const railRef = useRef<HTMLDivElement>(null)
  const frameRef = useRef(0)
  const chartData = useMemo(() => {
    if (!person) return []
    return chartSamples(person.timeline).map((pt) => ({
      t: pt.t,
      stress: pt.stress_score,
      cogLoad: pt.cognitive_load_score,
      valencePct: Math.round(((pt.valence + 1) / 2) * 100),
      arousalPct: Math.round(((pt.arousal + 1) / 2) * 100),
      valence: pt.valence,
      arousal: pt.arousal,
      happiness: Math.round((pt.emotions.happiness || 0) * 100),
      negative: Math.round(
        ((pt.emotions.anger || 0) +
          (pt.emotions.disgust || 0) +
          (pt.emotions.contempt || 0) +
          (pt.emotions.fear || 0) +
          (pt.emotions.sadness || 0)) *
          100,
      ),
      neutral: Math.round((pt.emotions.neutral || 0) * 100),
      dominant: pt.dominant_emotion,
      blinkBpm: pt.blink_rate_bpm,
      gazeDeg: pt.gaze_aversion_deg,
    }))
  }, [person])

  const filteredMicros = useMemo(
    () =>
      person
        ? microExpressions.filter((m) => m.person_id === person.person_id)
        : microExpressions,
    [microExpressions, person],
  )

  const filteredUtts = useMemo(
    () =>
      person ? utterances.filter((u) => u.speaker_id === person.person_id) : utterances,
    [utterances, person],
  )

  const safeDur = Math.max(1, durationSec)

  const ticks = useMemo(() => rulerTicks(safeDur), [safeDur])
  const now = person ? nearestPoint(person.timeline, currentTime) : null
  const pct = (t: number) => Math.max(0, Math.min(100, (t / safeDur) * 100))

  useEffect(() => () => cancelAnimationFrame(frameRef.current), [])

  const seekToClientX = (clientX: number) => {
    const rect = railRef.current?.getBoundingClientRect()
    if (!rect) return
    onSeek(Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * safeDur)
  }

  // Press anywhere on the shared axis to jump, keep dragging to scrub.
  const startScrub = (e: React.PointerEvent) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest('button')) return
    e.preventDefault()
    seekToClientX(e.clientX)
    const onMove = (ev: PointerEvent) => {
      cancelAnimationFrame(frameRef.current)
      frameRef.current = requestAnimationFrame(() => seekToClientX(ev.clientX))
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
  }

  // Curves do not depend on the playhead, so they are not rebuilt on every clock tick.
  const loadChart = useMemo(
    () => (
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={chartData} margin={{ top: 6, right: 0, left: 0, bottom: 0 }}>
          <XAxis hide dataKey="t" type="number" domain={[0, safeDur]} />
          <YAxis hide domain={[0, 100]} />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: PALETTE.line2 }}
            contentStyle={tooltipStyle}
            labelStyle={{ color: PALETTE.dim }}
            labelFormatter={(v) => formatTime(Number(v))}
            formatter={(value: number, name: string) => [Math.round(value), name === 'stress' ? '压力' : '认知负荷']}
          />
          <ReferenceLine y={50} stroke={PALETTE.line} />
          <Area type="monotone" dataKey="stress" stroke={PALETTE.crit} fill={PALETTE.crit} fillOpacity={0.14} strokeWidth={1.5} isAnimationActive={false} />
          <Line type="monotone" dataKey="cogLoad" stroke={PALETTE.warn} strokeWidth={1.5} dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    ),
    [chartData, safeDur],
  )

  const moodChart = useMemo(
    () => (
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={chartData} margin={{ top: 6, right: 0, left: 0, bottom: 0 }}>
          <XAxis hide dataKey="t" type="number" domain={[0, safeDur]} />
          <YAxis hide domain={[0, 100]} />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: PALETTE.line2 }}
            contentStyle={tooltipStyle}
            labelStyle={{ color: PALETTE.dim }}
            labelFormatter={(v) => formatTime(Number(v))}
            formatter={(value: number, name: string, item: { payload?: { dominant?: string; valence?: number } }) => {
              if (name === 'happiness') return [`${value}%`, '积极情绪']
              if (name === 'negative') return [`${value}%`, '负向情绪']
              const raw = item?.payload?.valence ?? 0
              const dom = item?.payload?.dominant || 'neutral'
              return [`${raw >= 0 ? '+' : ''}${raw.toFixed(2)}（${EMOTION_META[dom]?.label || dom}）`, '效价']
            }}
          />
          <ReferenceLine y={50} stroke={PALETTE.line2} strokeDasharray="2 4" />
          <Area type="monotone" dataKey="happiness" stroke={PALETTE.ok} fill={PALETTE.ok} fillOpacity={0.12} strokeWidth={1.2} isAnimationActive={false} />
          <Area type="monotone" dataKey="negative" stroke={PALETTE.alt} fill={PALETTE.alt} fillOpacity={0.12} strokeWidth={1.2} isAnimationActive={false} />
          <Line type="monotone" dataKey="valencePct" stroke={PALETTE.info} strokeWidth={1.5} dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    ),
    [chartData, safeDur],
  )

  const reading = (label: string, value: string, color: string) => (
    <div className="flex items-baseline justify-between gap-1">
      <span className="text-dim">{label}</span>
      <span className={`num font-bold ${color}`}>{value}</span>
    </div>
  )

  return (
    <section aria-label="四轨时间轴" className="flex h-full min-h-[270px] flex-col bg-panel select-none">
      <div className="panel-head">
        <div className="flex min-w-0 items-baseline gap-3">
          <h2 className="panel-title">时间轴</h2>
          {person && <span className="truncate text-xs text-dim">{person.display_name}</span>}
        </div>
        <span className="num text-xs text-ink-2">
          <strong className="text-ink">{formatTime(currentTime)}</strong> / {formatTime(durationSec)}
        </span>
      </div>

      <div className="flex min-h-0 flex-1">
        {/* Gutter: what each track measures, with its value under the playhead */}
        <div className="flex shrink-0 flex-col divide-y divide-line text-2xs">
          <div className={`${GUTTER} flex min-h-[76px] flex-1 flex-col justify-center gap-1`}>
            {reading('压力', now ? String(Math.round(now.stress_score)) : '–', 'text-crit')}
            {reading('认知负荷', now ? String(Math.round(now.cognitive_load_score)) : '–', 'text-warn')}
          </div>
          <div className={`${GUTTER} flex min-h-[76px] flex-1 flex-col justify-center gap-1`}>
            {reading('效价', now ? `${now.valence >= 0 ? '+' : ''}${now.valence.toFixed(2)}` : '–', 'text-info')}
            {reading('积极', now ? `${Math.round((now.emotions.happiness || 0) * 100)}%` : '–', 'text-ok')}
            {reading('负向', now ? `${Math.round(['anger', 'disgust', 'contempt', 'fear', 'sadness'].reduce((n, k) => n + (now.emotions[k] || 0), 0) * 100)}%` : '–', 'text-alt')}
          </div>
          <div className={`${GUTTER} flex h-8 flex-col justify-center`}>
            {reading('微表情', String(filteredMicros.length), 'text-ink-2')}
          </div>
          <div
            className={`${GUTTER} flex h-8 flex-col justify-center`}
            title="绿色为高一致，橙色为轻度线索，红色为显著反差"
          >
            {reading('言行一致', String(filteredUtts.length), 'text-ink-2')}
          </div>
          <div className={`${GUTTER} h-[22px]`} />
        </div>

        {/* Shared axis: all four tracks and the ruler use the same horizontal scale */}
        <div className="relative min-w-0 flex-1 pr-3">
          <div
            ref={railRef}
            onPointerDown={startScrub}
            className="relative flex h-full cursor-crosshair touch-none flex-col divide-y divide-line"
          >
            {ticks.map((t) => (
              <div key={t} aria-hidden="true" className="pointer-events-none absolute inset-y-0 w-px !border-0 bg-line/70" style={{ left: `${pct(t)}%` }} />
            ))}

            <div className="relative min-h-[76px] flex-1"><div className="absolute inset-0">{loadChart}</div></div>
            <div className="relative min-h-[76px] flex-1"><div className="absolute inset-0">{moodChart}</div></div>

            <div className="relative h-8 shrink-0">
              {filteredMicros.map((ev) => (
                <button
                  key={ev.id}
                  type="button"
                  aria-label={`${formatTime(ev.apex_t)} ${ev.label_zh}`}
                  title={`${formatTime(ev.apex_t)}  ${ev.label_zh}  ${ev.duration_ms}ms  Z=${ev.peak_z_score}`}
                  onClick={() => onSeek(Math.max(0, ev.onset_t - 0.3))}
                  style={{ left: `${pct(ev.apex_t)}%` }}
                  className="group absolute inset-y-0 z-10 flex w-3 -translate-x-1/2 items-center justify-center"
                >
                  <span
                    className={`h-4 w-[5px] rounded-[1px] transition-[height] group-hover:h-6 ${
                      ev.category === 'masked_smile' ? 'bg-warn' : 'bg-crit'
                    }`}
                  />
                </button>
              ))}
              {filteredMicros.length === 0 && (
                <span className="absolute inset-0 flex items-center px-3 text-2xs text-mute">没有检出微表情</span>
              )}
            </div>

            <div className="relative h-8 shrink-0">
              {filteredUtts.map((u) => {
                const left = pct(u.start_t)
                const isCurrent = currentTime >= u.start_t && currentTime <= u.end_t
                return (
                  <button
                    key={u.id}
                    type="button"
                    title={`${formatTime(u.start_t)}–${formatTime(u.end_t)}  一致性 ${Math.round(u.congruence_score)}  ${u.text}`}
                    onClick={() => onSeek(Math.max(0, u.start_t - 0.3))}
                    style={{
                      left: `${Math.min(99, left)}%`,
                      width: `max(4px, calc(${Math.min(100 - left, pct(u.end_t) - left)}% - 1px))`,
                      backgroundColor: congruenceBadge(u.congruence_score).barColor,
                    }}
                    className={`@container absolute inset-y-1.5 z-10 overflow-hidden rounded-[2px] px-1 text-left text-2xs leading-5 text-act-ink transition-opacity hover:opacity-100 ${
                      isCurrent ? 'outline-2 outline-white' : 'opacity-70'
                    }`}
                  >
                    <span className="hidden truncate @min-[48px]:block">{u.text}</span>
                  </button>
                )
              })}
              {filteredUtts.length === 0 && (
                <span className="absolute inset-0 flex items-center px-3 text-2xs text-mute">这个人没有发言</span>
              )}
            </div>

            <div
              role="slider"
              tabIndex={0}
              aria-label="播放位置"
              aria-valuemin={0}
              aria-valuemax={Math.round(safeDur)}
              aria-valuenow={Math.round(currentTime)}
              aria-valuetext={formatTime(currentTime)}
              onKeyDown={(e) => {
                const step = e.shiftKey ? 1 : 0.2
                if (e.key === 'ArrowLeft') onSeek(Math.max(0, currentTime - step))
                else if (e.key === 'ArrowRight') onSeek(Math.min(safeDur, currentTime + step))
                else return
                e.preventDefault()
              }}
              className="relative h-[22px] shrink-0 overflow-hidden"
            >
              {ticks.filter((t) => pct(t) <= 90).map((t) => (
                <span
                  key={t}
                  style={{ left: `${pct(t)}%` }}
                  className="num absolute top-0.5 pl-1 text-2xs text-mute"
                >
                  {formatTime(t, false)}
                </span>
              ))}
            </div>

            {/* One playhead through every track */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 z-20 w-px !border-0 bg-white"
              style={{ left: `${pct(currentTime)}%` }}
            >
              <span className="absolute bottom-0 left-1/2 h-0 w-0 -translate-x-1/2 border-x-[5px] border-b-[7px] border-x-transparent border-b-white" />
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
