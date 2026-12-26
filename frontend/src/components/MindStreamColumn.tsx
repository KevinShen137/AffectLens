import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Crosshair } from 'lucide-react'
import type { InnerMonologueEntry, PersonSummary } from '../types/analysis'
import { formatTime } from '../utils/format'

interface Props {
  entries: InnerMonologueEntry[]
  persons: PersonSummary[]
  selectedPersonId: string | 'auto'
  currentTime: number
  autoFollow?: boolean
  showHeader?: boolean
  onSeek: (t: number) => void
}

const CONF_ZH: Record<string, string> = {
  high: '高把握',
  medium: '中等',
  low: '推测',
}

export const MindStreamColumn: React.FC<Props> = ({
  entries,
  persons,
  selectedPersonId,
  currentTime,
  autoFollow = true,
  showHeader = true,
  onSeek,
}) => {
  const [userBrowsing, setUserBrowsing] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<string, HTMLDivElement | null>>({})
  const lastManualAt = useRef(0)
  const lastCentered = useRef<string | null>(null)
  const timerRef = useRef<number | null>(null)

  const nameMap = useMemo(() => {
    const m = new Map<string, string>()
    for (const p of persons) m.set(p.person_id, p.display_name)
    return m
  }, [persons])

  const filtered = useMemo(() => {
    if (selectedPersonId === 'auto') return entries
    return entries.filter((e) => e.person_id === selectedPersonId)
  }, [entries, selectedPersonId])

  const activeEntryId = useMemo(() => {
    if (!filtered.length) return null
    const exact = filtered.find((e) => currentTime >= e.start_t && currentTime <= e.end_t)
    if (exact) return exact.id
    // Otherwise hold the most recent thought that already started within the last 6s
    let latest: InnerMonologueEntry | null = null
    for (const e of filtered) {
      if (e.start_t <= currentTime + 0.25) latest = e
    }
    if (latest && currentTime - latest.end_t <= 6.5) return latest.id
    return null
  }, [filtered, currentTime])

  const scrollCardToCenter = (id: string) => {
    const container = containerRef.current
    const el = itemRefs.current[id]
    if (!container || !el) return
    const targetTop =
      el.offsetTop - container.offsetTop - container.clientHeight / 2 + el.clientHeight / 2
    container.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' })
  }

  useEffect(() => {
    if (!autoFollow || !activeEntryId) return
    if (lastCentered.current === activeEntryId) return
    if (Date.now() - lastManualAt.current < 5000) return
    lastCentered.current = activeEntryId
    scrollCardToCenter(activeEntryId)
  }, [activeEntryId, autoFollow])

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current)
    }
  }, [])

  const onManualScroll = () => {
    lastManualAt.current = Date.now()
    setUserBrowsing(true)
    if (timerRef.current) window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => setUserBrowsing(false), 5200)
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden bg-ground/60">
      {showHeader && (
        <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-line bg-panel px-3">
          <div className="min-w-0">
            <div className="truncate text-xs font-bold text-ink">实时读心流</div>
            <div className="num text-2xs text-dim">{filtered.length} 个思绪节点 · 随播放同步</div>
          </div>
          {activeEntryId && (
            <span className="shrink-0 rounded-[2px] bg-act px-1.5 text-2xs font-bold text-act-ink">此刻</span>
          )}
        </div>
      )}

      <div
        ref={containerRef}
        onWheel={onManualScroll}
        onTouchMove={onManualScroll}
        className="flex-1 divide-y divide-line overflow-y-auto"
      >
        {filtered.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs leading-relaxed text-mute">
            暂无实时读心流。可在下方报告区选一套 Prompt 方案点「重新推理」立即生成（免重跑视频）。
          </div>
        ) : (
          filtered.map((entry) => {
            const isCurrent = entry.id === activeEntryId
            const isPast = currentTime > entry.end_t
            const personLabel = nameMap.get(entry.person_id) || entry.person_id
            const seek = () => {
              lastManualAt.current = 0
              setUserBrowsing(false)
              lastCentered.current = entry.id
              onSeek(Math.max(0, entry.timestamp - 0.2))
            }
            return (
              <div
                key={entry.id}
                ref={(el) => {
                  itemRefs.current[entry.id] = el
                }}
                role="button"
                tabIndex={0}
                aria-current={isCurrent || undefined}
                onClick={seek}
                onKeyDown={(e) => {
                  if (e.key !== 'Enter' && e.key !== ' ') return
                  e.preventDefault()
                  seek()
                }}
                className={`relative cursor-pointer px-3 py-3 transition-colors focus-visible:-outline-offset-2 ${
                  isCurrent ? 'bg-raised' : 'hover:bg-raised/50'
                }`}
              >
                {isCurrent && (
                  <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-white" />
                )}

                <div className="flex flex-wrap items-center justify-between gap-1.5 text-2xs">
                  <span className={`num whitespace-nowrap ${isCurrent ? 'text-ink' : 'text-dim'}`}>
                    {formatTime(entry.timestamp)}　{personLabel}
                  </span>
                  <div className="flex items-center gap-1.5">
                    {entry.psychological_shift && (
                      <span className="rounded-[2px] border border-alt/40 bg-alt/10 px-1.5 text-2xs text-alt">
                        {entry.psychological_shift}
                      </span>
                    )}
                    <span className="text-mute">{CONF_ZH[entry.confidence] || entry.confidence}</span>
                  </div>
                </div>

                <p
                  className={`mt-1.5 text-[13px] leading-[1.68] ${
                    isCurrent ? 'font-bold text-white' : isPast ? 'text-dim' : 'text-ink-2'
                  }`}
                >
                  {entry.inner_thought}
                </p>

                {entry.trigger_cue && (
                  <p className="mt-1.5 text-2xs leading-relaxed text-dim">
                    <span className="text-info">线索</span>　{entry.trigger_cue}
                  </p>
                )}
              </div>
            )
          })
        )}
      </div>

      {userBrowsing && activeEntryId && (
        <button
          type="button"
          onClick={() => {
            lastManualAt.current = 0
            setUserBrowsing(false)
            lastCentered.current = activeEntryId
            scrollCardToCenter(activeEntryId)
          }}
          className="btn btn-sm btn-primary absolute right-4 bottom-3 z-20"
        >
          <Crosshair className="h-3 w-3" />
          回到当前思绪
        </button>
      )}
    </div>
  )
}
