import React from 'react'
import { User } from 'lucide-react'
import type { PersonSummary } from '../types/analysis'
import { getCropUrl } from '../api/client'
import { congruenceBadge } from '../utils/format'

interface Props {
  sessionId: string
  persons: PersonSummary[]
  selectedPersonId: string | 'auto'
  onSelect: (id: string | 'auto') => void
}

export const SpeakerSelector: React.FC<Props> = ({
  sessionId,
  persons,
  selectedPersonId,
  onSelect,
}) => {
  if (persons.length === 0) return null

  const cell = (active: boolean) =>
    `flex h-11 items-center gap-2.5 px-3 text-left transition-colors ${
      active ? 'bg-act text-act-ink' : 'bg-panel text-ink-2 hover:bg-raised hover:text-ink'
    }`

  return (
    <div
      role="group"
      aria-label="选择观察对象"
      className="flex flex-wrap gap-px *:grow overflow-hidden rounded-ctl border border-line-2 bg-line-2"
    >
      {persons.length > 1 && (
        <button
          type="button"
          aria-pressed={selectedPersonId === 'auto'}
          onClick={() => onSelect('auto')}
          className={cell(selectedPersonId === 'auto')}
          title="并列显示所有人，时间轴自动跟随当前说话的人"
        >
          <span className="text-xs">
            <span className="block font-bold">全部人物</span>
            <span className="block text-2xs opacity-75">跟随说话人</span>
          </span>
        </button>
      )}

      {persons.map((p) => {
        const active = selectedPersonId === p.person_id
        const avatar = getCropUrl(sessionId, p.avatar_crop)
        const badge = congruenceBadge(p.mean_congruence)
        return (
          <button
            key={p.person_id}
            type="button"
            aria-pressed={active}
            onClick={() => onSelect(p.person_id)}
            title={`一致性 ${Math.round(p.mean_congruence)}（${badge.label}），清晰度 ${Math.round(p.frontal_quality_avg * 100)}%`}
            className={cell(active)}
          >
            {avatar ? (
              <img src={avatar} alt="" className="h-8 w-8 shrink-0 rounded-ctl object-cover" />
            ) : (
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-ctl bg-raised text-dim">
                <User className="h-4 w-4" />
              </span>
            )}
            <span className="min-w-0">
              <span className="flex items-center gap-2 text-xs font-bold">
                <span className="max-w-[12ch] truncate">{p.display_name}</span>
                <span className="num inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: badge.barColor }} />
                  {Math.round(p.mean_congruence)}
                </span>
              </span>
              <span className="num block text-2xs whitespace-nowrap opacity-75">
                {p.utterance_count} 句，微表情 {p.micro_expression_count}
              </span>
            </span>
          </button>
        )
      })}
    </div>
  )
}
