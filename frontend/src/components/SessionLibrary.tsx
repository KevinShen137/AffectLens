import React from 'react'
import { Camera, FileVideo, RotateCw, Trash2 } from 'lucide-react'
import type { SessionMetadata } from '../types/analysis'
import { congruenceBadge, formatTime } from '../utils/format'

interface Props {
  sessions: SessionMetadata[]
  onOpen: (sessionId: string) => void
  onAttachJob: (meta: SessionMetadata) => void
  onResumeConfirmation: (sessionId: string) => void
  onRetry: (sessionId: string) => void
  onDelete: (sessionId: string) => void
}

export const SessionLibrary: React.FC<Props> = ({
  sessions,
  onOpen,
  onAttachJob,
  onResumeConfirmation,
  onRetry,
  onDelete,
}) => {
  if (sessions.length === 0) {
    return (
      <div className="mx-auto max-w-xl px-4 py-24">
        <h1 className="text-xl font-bold text-ink">还没有分析记录</h1>
        <p className="mt-2 text-[13px] leading-relaxed text-dim">
          在「视频分析」载入视频，或在「实时摄像头」归档一次复盘，记录会保存在这里。
        </p>
      </div>
    )
  }

  const cols = 'lg:grid-cols-[minmax(0,1fr)_64px_56px_64px_84px_minmax(200px,260px)_150px_112px]'

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-6">
      <h1 className="mb-4 text-xl font-bold text-ink">历史会话</h1>
      <div className="panel overflow-hidden">
        <div className={`hidden gap-4 border-b border-line px-4 py-2 text-2xs text-dim lg:grid ${cols}`}>
          <span>名称</span>
          <span className="text-right">时长</span>
          <span className="text-right">人数</span>
          <span className="text-right">微表情</span>
          <span className="text-right">大小</span>
          <span className="pl-6">状态</span>
          <span>创建时间</span>
          <span />
        </div>

        <ul className="divide-y divide-line">
          {sessions.map((s) => {
            const badge = s.overall_congruence_score != null ? congruenceBadge(s.overall_congruence_score) : null
            const isRunning = s.status === 'queued' || s.status === 'processing'
            const isAwaiting = s.status === 'awaiting_confirmation'
            const canRetry =
              (s.status === 'interrupted' || s.status === 'cancelled' || s.status === 'failed') &&
              s.has_source_video !== false &&
              s.source_type === 'video'
            const canOpen = s.status !== 'cancelled'
            const Icon = s.source_type === 'webcam' ? Camera : FileVideo
            const open = () => {
              if (s.status === 'completed') onOpen(s.session_id)
              else if (isRunning || s.status === 'failed' || s.status === 'interrupted') onAttachJob(s)
              else if (isAwaiting) onResumeConfirmation(s.session_id)
            }
            const size = !s.file_size_mb
              ? '–'
              : s.file_size_mb >= 1024
                ? `${(s.file_size_mb / 1024).toFixed(2)} GB`
                : `${s.file_size_mb.toFixed(1)} MB`

            return (
              <li
                key={s.session_id}
                onClick={open}
                className={`grid grid-cols-2 items-center gap-x-4 gap-y-2 px-4 py-3 text-xs transition-colors ${cols} ${
                  canOpen ? 'cursor-pointer hover:bg-raised' : ''
                }`}
              >
                <div className="col-span-2 flex min-w-0 items-center gap-3 lg:col-span-1">
                  <Icon className="h-4 w-4 shrink-0 text-dim" />
                  <div className="min-w-0">
                    {canOpen ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          open()
                        }}
                        className="block max-w-full truncate text-left text-[13px] font-bold text-ink"
                        title={s.title}
                      >
                        {s.title}
                      </button>
                    ) : (
                      <span className="block truncate text-[13px] font-bold text-ink-2" title={s.title}>{s.title}</span>
                    )}
                    <span className="block truncate text-2xs text-mute">{s.provider}</span>
                  </div>
                </div>
                <span className="num text-ink-2 lg:text-right"><span className="text-mute lg:hidden">时长 </span>{formatTime(s.duration_sec, false)}</span>
                <span className="num text-ink-2 lg:text-right"><span className="text-mute lg:hidden">人数 </span>{s.person_count}</span>
                <span className="num text-ink-2 lg:text-right"><span className="text-mute lg:hidden">微表情 </span>{s.micro_expression_count}</span>
                <span className="num whitespace-nowrap text-ink-2 lg:text-right"><span className="text-mute lg:hidden">大小 </span>{size}</span>

                <div className="col-span-2 min-w-0 lg:col-span-1 lg:pl-6">
                  {s.status === 'completed' ? (
                    badge ? (
                      <span className="inline-flex items-center gap-2">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: badge.barColor }} />
                        <span className="num text-ink">一致性 {Math.round(s.overall_congruence_score!)}</span>
                        <span className="text-dim">{badge.label}</span>
                      </span>
                    ) : (
                      <span className="text-dim">已完成</span>
                    )
                  ) : isRunning ? (
                    <div>
                      <div className="num flex justify-between gap-2 text-ink">
                        <span className="truncate">{s.status === 'queued' ? '排队中' : s.stage_label || '分析中'}</span>
                        <span>{Math.round(s.progress)}%</span>
                      </div>
                      <div className="mt-1.5 h-[3px] bg-line">
                        <div className="h-full bg-act" style={{ width: `${s.progress}%` }} />
                      </div>
                    </div>
                  ) : isAwaiting ? (
                    <span className="text-ink-2">等待确认人物</span>
                  ) : (
                    <span className="block truncate" title={s.stage_label}>
                      <span className={s.status === 'cancelled' ? 'text-ink-2' : 'text-crit'}>
                      {s.status === 'cancelled' ? '已中止' : s.status === 'interrupted' ? '服务重启中断' : '分析失败'}</span>
                      <span className="text-dim">　{s.stage_label}</span>
                    </span>
                  )}
                </div>

                <span className="num whitespace-nowrap text-dim">{s.created_at.replace('T', ' ').slice(0, 16)}</span>

                <div className="flex items-center justify-end gap-1">
                  {isAwaiting && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        onResumeConfirmation(s.session_id)
                      }}
                      className="btn btn-sm"
                    >
                      确认人物
                    </button>
                  )}
                  {canRetry && (
                    <button
                      type="button"
                      title="使用已上传的视频重新分析"
                      onClick={(e) => {
                        e.stopPropagation()
                        onRetry(s.session_id)
                      }}
                      className="btn btn-sm"
                    >
                      <RotateCw className="h-3 w-3" />
                      重试
                    </button>
                  )}
                  <button
                    type="button"
                    title="删除会话，释放磁盘空间"
                    aria-label={`删除 ${s.title}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      onDelete(s.session_id)
                    }}
                    className="btn btn-quiet btn-icon hover:not-disabled:text-crit"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}
