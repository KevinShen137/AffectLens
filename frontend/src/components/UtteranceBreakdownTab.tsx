import React, { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeftRight, Crosshair, User } from 'lucide-react'
import type { InnerMonologueEntry, PersonSummary, UtteranceAnalysis } from '../types/analysis'
import { getCropUrl } from '../api/client'
import {
  EMOTION_META,
  congruenceBadge,
  duchenneBadge,
  formatTime,
  vocalEmotionZh,
} from '../utils/format'
import { MindStreamColumn } from './MindStreamColumn'

interface Props {
  sessionId: string
  persons: PersonSummary[]
  utterances: UtteranceAnalysis[]
  monologueStream?: InnerMonologueEntry[]
  selectedPersonId: string | 'auto'
  currentTime: number
  onSeek: (t: number) => void
  onFixSpeaker?: (uttId: string, newSpeakerId: string) => Promise<void>
}

const HEAD_GESTURE_ZH: Record<string, string> = {
  nod: '点头',
  shake: '摇头',
  tilt: '歪头',
  still: '头部不动',
  none: '',
}

const SENTIMENT_ZH: Record<string, string> = {
  positive: '正向',
  negative: '负向',
  neutral: '中性',
  mixed: '矛盾',
}

interface ColumnProps {
  sessionId: string
  person: PersonSummary | null
  allPersons: PersonSummary[]
  items: UtteranceAnalysis[]
  activeUtteranceId: string | null
  currentTime: number
  autoFollow: boolean
  compact: boolean
  onSeek: (t: number) => void
  onFixSpeaker?: (uttId: string, newSpeakerId: string) => Promise<void>
}

const UtteranceLyricsColumn: React.FC<ColumnProps> = ({
  sessionId,
  person,
  allPersons,
  items,
  activeUtteranceId,
  currentTime,
  autoFollow,
  compact,
  onSeek,
  onFixSpeaker,
}) => {
  const [userBrowsing, setUserBrowsing] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<string, HTMLDivElement | null>>({})
  const lastManualAt = useRef(0)
  const lastCentered = useRef<string | null>(null)
  const timerRef = useRef<number | null>(null)

  const colActiveId = activeUtteranceId
  const pastEnd = items.reduce((last, u) =>
    currentTime > u.end_t ? Math.max(last, u.end_t) : last, -Infinity)

  const scrollCardToCenter = (id: string) => {
    const container = containerRef.current
    const el = itemRefs.current[id]
    if (!container || !el) return
    const targetTop =
      el.offsetTop - container.offsetTop - container.clientHeight / 2 + el.clientHeight / 2
    container.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' })
  }

  useEffect(() => {
    if (!autoFollow || !colActiveId) return
    if (lastCentered.current === colActiveId) return
    if (Date.now() - lastManualAt.current < 5000) return
    lastCentered.current = colActiveId
    scrollCardToCenter(colActiveId)
  }, [colActiveId, autoFollow])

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

  const avatar = person ? getCropUrl(sessionId, person.avatar_crop) : null
  const isSpeakerTalkingNow = Boolean(colActiveId)

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden border-r border-line last:border-r-0">
      {person && (
        <div
          className={`flex h-12 shrink-0 items-center gap-2.5 border-b px-3 transition-colors ${
            isSpeakerTalkingNow ? 'border-act bg-raised' : 'border-line'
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
              {items.length} 句，一致性 {Math.round(person.mean_congruence)}
            </div>
          </div>
          {isSpeakerTalkingNow && (
            <span className="shrink-0 rounded-[2px] bg-act px-1.5 text-2xs font-bold text-act-ink">发言</span>
          )}
        </div>
      )}

      <div
        ref={containerRef}
        onWheel={onManualScroll}
        onTouchMove={onManualScroll}
        className="flex-1 divide-y divide-line overflow-y-auto"
      >
        {items.length === 0 && (
          <div className="px-4 py-8 text-center text-xs text-mute">没有符合条件的发言</div>
        )}

        {useMemo(() => items.map((u) => {
          const isCurrent = u.id === activeUtteranceId
          const isPast = pastEnd >= u.end_t
          const badge = congruenceBadge(u.congruence_score)
          const emoMeta = EMOTION_META[u.dominant_face_emotion] || EMOTION_META.neutral
          const dBadge = duchenneBadge(u.duchenne_label)
          const gestureTxt = HEAD_GESTURE_ZH[u.head_gesture]
          const seek = () => {
            lastManualAt.current = 0
            setUserBrowsing(false)
            lastCentered.current = u.id
            onSeek(Math.max(0, u.start_t - 0.15))
          }

          return (
            <div
              key={u.id}
              ref={(el) => {
                itemRefs.current[u.id] = el
              }}
              role="button"
              tabIndex={0}
              aria-current={isCurrent || undefined}
              onClick={seek}
              onKeyDown={(e) => {
                if (e.target !== e.currentTarget || (e.key !== 'Enter' && e.key !== ' ')) return
                e.preventDefault()
                seek()
              }}
              className={`relative cursor-pointer px-3 py-3 transition-colors focus-visible:-outline-offset-2 ${
                isCurrent ? 'bg-raised' : 'hover:bg-raised/50'
              }`}
            >
              {isCurrent && <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-white" />}

              <div className="flex items-center justify-between gap-2 text-2xs">
                <span className={`num whitespace-nowrap ${isCurrent ? 'text-ink' : 'text-dim'}`}>
                  {formatTime(u.start_t)}–{formatTime(u.end_t)}
                </span>
                <span
                  className="num inline-flex items-center gap-1.5 font-bold whitespace-nowrap"
                  style={{ color: badge.barColor }}
                  title={`言行一致性 ${Math.round(u.congruence_score)}`}
                >
                  {!compact && badge.label}
                  <span>{Math.round(u.congruence_score)}</span>
                </span>
              </div>

              <p
                className={`mt-1.5 text-[13px] leading-[1.65] ${
                  isCurrent ? 'font-bold text-white' : isPast ? 'text-dim' : 'text-ink-2'
                }`}
              >
                {u.text}
              </p>

              {/* What was said, how it sounded, what the face did: the three channels being compared */}
              <dl className="mt-2 flex flex-wrap gap-x-3 gap-y-0.5 text-2xs">
                <div className="flex gap-1"><dt className="text-mute">言</dt><dd className="text-ink-2">{SENTIMENT_ZH[u.text_sentiment]}</dd></div>
                <div className="flex gap-1"><dt className="text-mute">声</dt><dd className="text-ink-2">{vocalEmotionZh(u.acoustic.vocal_emotion)}</dd></div>
                <div className="flex gap-1"><dt className="text-mute">面</dt><dd className={emoMeta.textClass}>{emoMeta.label}{dBadge ? `，${dBadge.text}` : ''}</dd></div>
                {gestureTxt && (
                  <div className="flex gap-1"><dt className="text-mute">头</dt><dd className="text-ink-2">{gestureTxt}</dd></div>
                )}
              </dl>

              <div className="mt-2 grid grid-cols-2 gap-3 text-2xs text-mute">
                {[
                  { label: '压力', value: u.stress_score, bar: 'bg-crit' },
                  { label: '负荷', value: u.cognitive_load_score, bar: 'bg-warn' },
                ].map((m) => (
                  <div key={m.label} className="flex items-center gap-1.5">
                    <span className="shrink-0">{m.label}</span>
                    <span className="h-[3px] min-w-0 flex-1 bg-line">
                      <span className={`block h-full ${m.bar}`} style={{ width: `${Math.min(100, m.value)}%` }} />
                    </span>
                    <span className="num text-ink-2">{Math.round(m.value)}</span>
                  </div>
                ))}
              </div>

              {u.evidence_tags.length > 0 && (
                <ul className="mt-2 space-y-0.5 text-2xs text-dim">
                  {u.evidence_tags.slice(0, compact ? 3 : 6).map((tag, i) => (
                    <li key={i}>{tag}</li>
                  ))}
                </ul>
              )}

              {u.inferred_thought && (
                <p className={`mt-2 border-t border-line pt-2 text-xs leading-relaxed ${isCurrent ? 'text-ink' : 'text-dim'}`}>
                  <span className="text-alt">推测</span>　{u.inferred_thought}
                </p>
              )}

              {!compact && u.listener_reactions.length > 0 && (
                <ul className="mt-2 space-y-0.5 text-2xs text-dim">
                  {u.listener_reactions.map((lr, i) => (
                    <li key={i}>
                      <span className="text-ink-2">{lr.person_id} 在听</span>　{lr.note}
                    </li>
                  ))}
                </ul>
              )}

              {allPersons.length >= 2 && onFixSpeaker && (
                <button
                  type="button"
                  title="说话人判断有误时，改为下一位人物"
                  onClick={(e) => {
                    e.stopPropagation()
                    const curIdx = allPersons.findIndex((p) => p.person_id === u.speaker_id)
                    const nextP = allPersons[(curIdx + 1) % allPersons.length]
                    if (nextP) onFixSpeaker(u.id, nextP.person_id)
                  }}
                  className="mt-1.5 -ml-1 inline-flex items-center gap-1 rounded-ctl px-1 text-2xs text-mute hover:bg-line hover:text-ink"
                >
                  <ArrowLeftRight className="h-3 w-3" />
                  {u.speaker_id}，改说话人
                </button>
              )}
            </div>
          )
        }), [items, activeUtteranceId, pastEnd, allPersons, onSeek, onFixSpeaker, compact, sessionId])}
      </div>

      {userBrowsing && colActiveId && (
        <button
          type="button"
          onClick={() => {
            lastManualAt.current = 0
            setUserBrowsing(false)
            lastCentered.current = colActiveId
            scrollCardToCenter(colActiveId)
          }}
          className="btn btn-sm btn-primary absolute right-4 bottom-3 z-20"
        >
          <Crosshair className="h-3 w-3" />
          回到当前句
        </button>
      )}
    </div>
  )
}

export const UtteranceBreakdownTab: React.FC<Props> = ({
  sessionId,
  persons,
  utterances,
  monologueStream = [],
  selectedPersonId,
  currentTime,
  onSeek,
  onFixSpeaker,
}) => {
  const [onlyFlagged, setOnlyFlagged] = useState(false)
  const [autoFollow, setAutoFollow] = useState(true)
  const [parallelMode, setParallelMode] = useState(true)
  const [viewMode, setViewMode] = useState<'split' | 'utterances' | 'mind'>(() =>
    monologueStream.length > 0 ? 'split' : 'utterances',
  )

  useEffect(() => {
    if (monologueStream.length > 0 && viewMode === 'utterances') {
      setViewMode('split')
    }
  }, [monologueStream.length])

  const showParallel = parallelMode && persons.length >= 2 && selectedPersonId === 'auto' && viewMode === 'utterances'

  const filteredAll = useMemo(() => {
    return utterances.filter((u) => {
      if (!showParallel && selectedPersonId !== 'auto' && u.speaker_id !== selectedPersonId) {
        return false
      }
      if (onlyFlagged && u.congruence_score >= 72) return false
      return true
    })
  }, [utterances, selectedPersonId, onlyFlagged, showParallel])

  const bySpeaker = useMemo(() => {
    const groups = new Map<string, UtteranceAnalysis[]>()
    for (const u of filteredAll) {
      const list = groups.get(u.speaker_id) || []
      list.push(u)
      groups.set(u.speaker_id, list)
    }
    return groups
  }, [filteredAll])
  const activeId = (rows: UtteranceAnalysis[] = []) => (
    rows.find(u => currentTime >= u.start_t && currentTime <= u.end_t) ??
    rows.find(u => currentTime >= u.start_t - 0.15 && currentTime <= u.end_t + 0.35)
  )?.id ?? null

  // Cap simultaneous columns to top 4 speakers cleanly
  const displayPersons = useMemo(() => persons.slice(0, 4), [persons])

  return (
    <div className="flex h-full flex-col">
      <div className="panel-head">
        <div className="flex items-baseline gap-2">
          <h2 className="panel-title">逐句言行</h2>
          <span className="num text-2xs text-dim">{filteredAll.length} 句</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="seg" role="group" aria-label="读心视图">
            <button
              type="button"
              aria-pressed={viewMode === 'split'}
              onClick={() => setViewMode('split')}
              title="左列逐句言行 + 右列实时读心流同步滚动"
            >
              言行+读心
            </button>
            <button
              type="button"
              aria-pressed={viewMode === 'utterances'}
              onClick={() => setViewMode('utterances')}
            >
              仅言行
            </button>
            <button
              type="button"
              aria-pressed={viewMode === 'mind'}
              onClick={() => setViewMode('mind')}
            >
              仅读心{monologueStream.length > 0 ? `(${monologueStream.length})` : ''}
            </button>
          </div>
          {viewMode === 'utterances' && persons.length >= 2 && selectedPersonId === 'auto' && (
            <button type="button" aria-pressed={parallelMode} onClick={() => setParallelMode((v) => !v)} className="toggle" title="切换多人并列与单列时间流">
              并列
            </button>
          )}
          {viewMode !== 'mind' && (
            <button type="button" aria-pressed={onlyFlagged} onClick={() => setOnlyFlagged((v) => !v)} className="toggle" title="只看一致性低于 72 的句子">
              只看反差
            </button>
          )}
          <button type="button" aria-pressed={autoFollow} onClick={() => setAutoFollow((v) => !v)} className="toggle" title="播放时自动滚动到当前句与当前思绪">
            跟随
          </button>
        </div>
      </div>

      {/* Split Live Mind-Stream / Parallel N-Speaker Columns / Single Chronological Column */}
      {viewMode === 'mind' ? (
        <MindStreamColumn
          entries={monologueStream}
          persons={persons}
          selectedPersonId={selectedPersonId}
          currentTime={currentTime}
          autoFollow={autoFollow}
          showHeader={false}
          onSeek={onSeek}
        />
      ) : viewMode === 'split' ? (
        <div className="grid min-h-0 flex-1 grid-cols-2 divide-x divide-line overflow-x-auto">
          <div className="flex min-h-0 min-w-[200px] flex-col overflow-hidden">
            <UtteranceLyricsColumn
              sessionId={sessionId}
              person={
                selectedPersonId !== 'auto'
                  ? persons.find((p) => p.person_id === selectedPersonId) || null
                  : null
              }
              allPersons={persons}
              items={filteredAll}
              activeUtteranceId={activeId(filteredAll)}
              currentTime={currentTime}
              autoFollow={autoFollow}
              compact={true}
              onSeek={onSeek}
              onFixSpeaker={onFixSpeaker}
            />
          </div>
          <div className="flex min-h-0 min-w-[200px] flex-col overflow-hidden">
            <MindStreamColumn
              entries={monologueStream}
              persons={persons}
              selectedPersonId={selectedPersonId}
              currentTime={currentTime}
              autoFollow={autoFollow}
              showHeader={true}
              onSeek={onSeek}
            />
          </div>
        </div>
      ) : showParallel ? (
        <div
          className="grid min-h-0 flex-1 overflow-x-auto"
          style={{
            gridTemplateColumns: `repeat(${displayPersons.length}, minmax(205px, 1fr))`,
          }}
        >
          {displayPersons.map((p) => (
            <UtteranceLyricsColumn
              key={p.person_id}
              sessionId={sessionId}
              person={p}
              allPersons={persons}
              items={bySpeaker.get(p.person_id) || []}
              activeUtteranceId={activeId(bySpeaker.get(p.person_id))}
              currentTime={currentTime}
              autoFollow={autoFollow}
              compact={true}
              onSeek={onSeek}
              onFixSpeaker={onFixSpeaker}
            />
          ))}
        </div>
      ) : (
        <UtteranceLyricsColumn
          sessionId={sessionId}
          person={
            selectedPersonId !== 'auto'
              ? persons.find((p) => p.person_id === selectedPersonId) || null
              : null
          }
          allPersons={persons}
          items={filteredAll}
          activeUtteranceId={activeId(filteredAll)}
          currentTime={currentTime}
          autoFollow={autoFollow}
          compact={false}
          onSeek={onSeek}
          onFixSpeaker={onFixSpeaker}
        />
      )}
    </div>
  )
}
