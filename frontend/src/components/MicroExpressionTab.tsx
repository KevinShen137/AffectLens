import { nearestPoint } from '../utils/timeline'
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Crosshair, Grid2x2, User } from 'lucide-react'
import type { MicroExpressionEvent, PersonSummary } from '../types/analysis'
import { getCropUrl } from '../api/client'
import { AU_DESCRIPTIONS, formatTime } from '../utils/format'
import { Modal } from './Modal'

interface Props {
  sessionId: string
  persons: PersonSummary[]
  selectedPersonId: string | 'auto'
  fallbackPerson: PersonSummary | null
  microExpressions: MicroExpressionEvent[]
  currentTime: number
  onSeek: (t: number) => void
}

interface PersonMicroColumnProps {
  sessionId: string
  person: PersonSummary
  events: MicroExpressionEvent[]
  currentTime: number
  autoFollow: boolean
  compact: boolean
  onSeek: (t: number) => void
  onOpenGrid: (ev: MicroExpressionEvent) => void
}

const PersonMicroColumn: React.FC<PersonMicroColumnProps> = ({
  sessionId,
  person,
  events,
  currentTime,
  autoFollow,
  compact,
  onSeek,
  onOpenGrid,
}) => {
  const [userBrowsing, setUserBrowsing] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<string, HTMLDivElement | null>>({})
  const lastManualAt = useRef(0)
  const lastCentered = useRef<string | null>(null)
  const timerRef = useRef<number | null>(null)

  const currentPoint = nearestPoint(person.timeline, currentTime)

  const sortedAUs = useMemo(() => {
    if (!currentPoint) return []
    return Object.entries(currentPoint.aus)
      .filter(([k]) => k !== 'AU45')
      .sort((a, b) => b[1] - a[1])
  }, [currentPoint])

  const activeEventId = useMemo(() => {
    if (!events.length) return null
    let bestId: string | null = null
    let bestDist = Infinity
    for (const ev of events) {
      if (currentTime >= ev.onset_t - 0.7 && currentTime <= ev.offset_t + 1.2) {
        const d = Math.abs(currentTime - ev.apex_t)
        if (d < bestDist) {
          bestDist = d
          bestId = ev.id
        }
      }
    }
    return bestId
  }, [events, currentTime])

  const scrollCardToCenter = (id: string) => {
    const container = scrollRef.current
    const el = itemRefs.current[id]
    if (!container || !el) return
    const targetTop =
      el.offsetTop - container.offsetTop - container.clientHeight / 2 + el.clientHeight / 2
    container.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' })
  }

  useEffect(() => {
    if (!autoFollow || !activeEventId) return
    if (lastCentered.current === activeEventId) return
    if (Date.now() - lastManualAt.current < 5000) return
    lastCentered.current = activeEventId
    scrollCardToCenter(activeEventId)
  }, [activeEventId, autoFollow])

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current)
    }
  }, [])

  const markManual = () => {
    lastManualAt.current = Date.now()
    setUserBrowsing(true)
    if (timerRef.current) window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => setUserBrowsing(false), 5200)
  }

  const avatar = getCropUrl(sessionId, person.avatar_crop)

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden border-r border-line last:border-r-0">
      <div
        className={`flex h-12 shrink-0 items-center gap-2.5 border-b px-3 transition-colors ${
          activeEventId ? 'border-act bg-raised' : 'border-line'
        }`}
      >
        {avatar ? (
          <img src={avatar} alt="" className="h-8 w-8 shrink-0 rounded-ctl object-cover" />
        ) : (
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-ctl bg-raised text-dim">
            <User className="h-4 w-4" />
          </span>
        )}
        <div className="min-w-0 flex-1">
          <div className="truncate text-xs font-bold text-ink">{person.display_name}</div>
          <div className="num text-2xs whitespace-nowrap text-dim">
            {events.length} 次，压力 {Math.round(currentPoint?.stress_score ?? person.mean_stress)}
          </div>
        </div>
        {activeEventId && (
          <span className="shrink-0 rounded-[2px] bg-act px-1.5 text-2xs font-bold text-act-ink">触发</span>
        )}
      </div>

      {/* Live FACS readout, visible for every person at once */}
      <div className="shrink-0 border-b border-line bg-ground px-3 py-2.5">
        {currentPoint && (
          <>
            <div className="num mb-1.5 flex items-center justify-between text-2xs text-dim">
              <span>实时 AU</span>
              <span className={currentPoint.gaze_aversion_deg >= 22 ? 'text-warn' : ''}>
                视线偏离 {currentPoint.gaze_aversion_deg.toFixed(0)}°
              </span>
            </div>
            <div className="space-y-[3px]">
              {sortedAUs.slice(0, compact ? 5 : 6).map(([au, val]) => (
                <div key={au} className="grid grid-cols-[52px_1fr_26px] items-center gap-2 text-2xs" title={AU_DESCRIPTIONS[au]}>
                  <span className="num whitespace-nowrap text-ink-2">{au.replace('_', '/')}</span>
                  {/* The notches mark the 25% and 45% activation thresholds */}
                  <span className="relative h-2 bg-line/70">
                    <span
                      className={`absolute inset-y-0 left-0 transition-[width] duration-100 ${
                        val >= 0.45 ? 'bg-crit' : val >= 0.25 ? 'bg-warn' : 'bg-dim'
                      }`}
                      style={{ width: `${Math.min(100, Math.round(val * 100))}%` }}
                    />
                    <span className="absolute inset-y-0 left-1/4 w-px bg-ground" />
                    <span className="absolute inset-y-0 left-[45%] w-px bg-ground" />
                  </span>
                  <span className="num text-right text-dim">{Math.round(val * 100)}</span>
                </div>
              ))}
            </div>
          </>
        )}

        <dl className="num mt-2.5 flex flex-wrap justify-between gap-x-3 text-2xs">
          <div className="flex gap-1.5"><dt className="text-dim">真笑</dt><dd className="font-bold text-ok">{person.smile_stats.genuine}</dd></div>
          <div className="flex gap-1.5"><dt className="text-dim">礼貌笑</dt><dd className="font-bold text-warn">{person.smile_stats.polite_masked}</dd></div>
          <div className="flex gap-1.5"><dt className="text-dim">眨眼/分</dt><dd className="font-bold text-ink-2">{person.baseline_blink_bpm}</dd></div>
        </dl>
      </div>

      <div
        ref={scrollRef}
        onWheel={markManual}
        onTouchMove={markManual}
        className="flex-1 divide-y divide-line overflow-y-auto"
      >
        {events.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs text-mute">没有超出个人基线的微表情</div>
        ) : (
          events.map((ev) => {
            const isMasked = ev.category === 'masked_smile'
            const isActive = ev.id === activeEventId
            const crops = [
              { label: '起', t: ev.onset_t, url: getCropUrl(sessionId, ev.onset_crop) },
              { label: '峰', t: ev.apex_t, url: getCropUrl(sessionId, ev.apex_crop) },
              { label: '落', t: ev.offset_t, url: getCropUrl(sessionId, ev.offset_crop) },
            ]
            const seek = () => {
              lastManualAt.current = 0
              setUserBrowsing(false)
              lastCentered.current = ev.id
              onSeek(Math.max(0, ev.onset_t - 0.3))
            }
            return (
              <div
                key={ev.id}
                ref={(el) => {
                  itemRefs.current[ev.id] = el
                }}
                role="button"
                tabIndex={0}
                aria-current={isActive || undefined}
                onClick={seek}
                onKeyDown={(e) => {
                  if (e.key !== 'Enter' && e.key !== ' ') return
                  e.preventDefault()
                  seek()
                }}
                className={`relative cursor-pointer px-3 py-3 transition-colors focus-visible:-outline-offset-2 ${
                  isActive ? 'bg-raised' : 'hover:bg-raised/50'
                }`}
              >
                {isActive && <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-white" />}

                <div className="flex flex-wrap items-baseline justify-between gap-x-2">
                  <span className={`text-xs font-bold ${ev.event_type === 'freeze' ? 'text-alt' : isMasked ? 'text-warn' : 'text-crit'}`}>
                    {ev.label_zh}
                  </span>
                  <span className="num text-2xs whitespace-nowrap text-dim">
                    {formatTime(ev.apex_t)}　{ev.duration_ms}ms
                  </span>
                </div>

                {(ev.sources && ev.sources.length >= 2) || ev.grid_crop ? (
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    {ev.sources && ev.sources.length >= 2 && (
                      <span className="rounded-[2px] border border-info/40 bg-info/10 px-1.5 text-2xs text-info">
                        A+B 双路命中
                      </span>
                    )}
                    {ev.grid_crop && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          onOpenGrid(ev)
                        }}
                        className="btn btn-sm"
                      >
                        <Grid2x2 className="h-3 w-3" />
                        2×3 时序网格
                      </button>
                    )}
                  </div>
                ) : null}

                {/* Three-frame evidence as one contiguous strip; the apex frame is marked */}
                {crops.some((c) => c.url) && (
                  <div className="mt-2 grid grid-cols-3 gap-0.5">
                    {crops.map((c, i) => (
                      <figure key={c.label} className="min-w-0">
                        {c.url ? (
                          <img loading="lazy" src={c.url} alt={`${ev.label_zh}，${c.label}帧`} className="aspect-square w-full bg-well object-cover" />
                        ) : (
                          <div className="flex aspect-square items-center justify-center bg-well text-2xs text-mute">无图</div>
                        )}
                        <figcaption
                          className={`num flex justify-between border-t-2 px-0.5 pt-0.5 text-2xs ${
                            i === 1 ? (isMasked ? 'border-warn text-ink' : 'border-crit text-ink') : 'border-line-2 text-dim'
                          }`}
                        >
                          <span>{c.label}</span>
                          <span>{c.t.toFixed(1)}</span>
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                )}

                <p className={`mt-2 text-xs leading-relaxed ${isActive ? 'text-ink' : 'text-ink-2'}`}>{ev.description}</p>

                {ev.cloud_vlm_note && (
                  <p className="mt-1.5 text-xs leading-relaxed text-dim">
                    <span className="text-info">精核</span>　{ev.cloud_vlm_note}
                  </p>
                )}

                <div className="num mt-1.5 flex flex-wrap gap-x-3 text-2xs text-ink-2">
                  {Object.entries(ev.au_deltas).map(([au, delta]) => (
                    <span key={au} title={AU_DESCRIPTIONS[au]}>
                      {au.replace('_', '/')} +{Math.round(delta * 100)}%
                    </span>
                  ))}
                  <span className="text-mute" title="相对个人基线的偏离程度">Z {ev.peak_z_score}</span>
                </div>
              </div>
            )
          })
        )}
      </div>

      {userBrowsing && activeEventId && (
        <button
          type="button"
          onClick={() => {
            lastManualAt.current = 0
            setUserBrowsing(false)
            lastCentered.current = activeEventId
            scrollCardToCenter(activeEventId)
          }}
          className="btn btn-sm btn-primary absolute right-4 bottom-3 z-20"
        >
          <Crosshair className="h-3 w-3" />
          回到当前
        </button>
      )}
    </div>
  )
}

export const MicroExpressionTab: React.FC<Props> = ({
  sessionId,
  persons,
  selectedPersonId,
  fallbackPerson,
  microExpressions,
  currentTime,
  onSeek,
}) => {
  const [autoFollow, setAutoFollow] = useState(true)
  const [parallelMode, setParallelMode] = useState(true)
  const [gridEvent, setGridEvent] = useState<MicroExpressionEvent | null>(null)

  const showParallel = parallelMode && persons.length >= 2 && selectedPersonId === 'auto'
  const byPerson = useMemo(() => {
    const groups = new Map<string, MicroExpressionEvent[]>()
    for (const event of microExpressions) {
      const list = groups.get(event.person_id) || []
      list.push(event)
      groups.set(event.person_id, list)
    }
    return groups
  }, [microExpressions])
  const displayPersons = useMemo(() => persons.slice(0, 4), [persons])
  const singlePerson =
    selectedPersonId !== 'auto'
      ? persons.find((p) => p.person_id === selectedPersonId) || fallbackPerson
      : fallbackPerson

  return (
    <div className="flex h-full flex-col">
      <div className="panel-head">
        <div className="flex items-baseline gap-2">
          <h2 className="panel-title">微表情与 AU</h2>
          <span className="num text-2xs text-dim">{microExpressions.length} 次</span>
        </div>
        <div className="flex items-center gap-1">
          {persons.length >= 2 && selectedPersonId === 'auto' && (
            <button type="button" aria-pressed={parallelMode} onClick={() => setParallelMode((v) => !v)} className="toggle" title="同时查看每个人的实时 AU 与微表情">
              并列
            </button>
          )}
          <button type="button" aria-pressed={autoFollow} onClick={() => setAutoFollow((v) => !v)} className="toggle" title="播放时自动滚动到当前微表情">
            跟随
          </button>
        </div>
      </div>

      {showParallel ? (
        <div
          className="grid min-h-0 flex-1 overflow-x-auto"
          style={{
            gridTemplateColumns: `repeat(${displayPersons.length}, minmax(195px, 1fr))`,
          }}
        >
          {displayPersons.map((p) => (
            <PersonMicroColumn
              key={p.person_id}
              sessionId={sessionId}
              person={p}
              events={byPerson.get(p.person_id) || []}
              currentTime={currentTime}
              autoFollow={autoFollow}
              compact={true}
              onSeek={onSeek}
              onOpenGrid={setGridEvent}
            />
          ))}
        </div>
      ) : singlePerson ? (
        <PersonMicroColumn
          sessionId={sessionId}
          person={singlePerson}
          events={byPerson.get(singlePerson.person_id) || []}
          currentTime={currentTime}
          autoFollow={autoFollow}
          compact={false}
          onSeek={onSeek}
          onOpenGrid={setGridEvent}
        />
      ) : (
        <div className="p-8 text-center text-xs text-mute">没有检出清晰人脸</div>
      )}

      {gridEvent && (
        <Modal
          title={`法医时序取证网格 · ${gridEvent.person_id} @ ${formatTime(gridEvent.apex_t)}`}
          width="max-w-5xl"
          onClose={() => setGridEvent(null)}
          footer={
            <>
              <button
                type="button"
                onClick={() => {
                  onSeek(Math.max(0, gridEvent.onset_t - 0.3))
                  setGridEvent(null)
                }}
                className="btn btn-primary"
              >
                跳到该时刻播放
              </button>
              <button type="button" onClick={() => setGridEvent(null)} className="btn">
                关闭
              </button>
            </>
          }
        >
          <div className="space-y-4 p-5">
            <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
              {gridEvent.grid_crop && (
                <div>
                  <div className="mb-1.5 text-2xs text-dim">±1.0s 高清人脸时序网格（#1 → #6）</div>
                  <img
                    src={getCropUrl(sessionId, gridEvent.grid_crop) || ''}
                    alt="人脸时序网格"
                    className="w-full rounded-ctl border border-line bg-well object-contain"
                  />
                </div>
              )}
              {gridEvent.context_crop && (
                <div>
                  <div className="mb-1.5 text-2xs text-dim">中心时刻半身 / 全景语境帧（手部与肢体）</div>
                  <img
                    src={getCropUrl(sessionId, gridEvent.context_crop) || ''}
                    alt="语境帧"
                    className="w-full rounded-ctl border border-line bg-well object-contain"
                  />
                </div>
              )}
            </div>
            {gridEvent.cloud_vlm_note && (
              <div className="rounded-ctl border border-line bg-well px-3 py-2.5 text-xs leading-relaxed text-ink-2">
                <span className="font-bold text-info">Step 3 客观 FACS 时序取证：</span>
                {gridEvent.cloud_vlm_note}
              </div>
            )}
          </div>
        </Modal>
      )}
    </div>
  )
}
