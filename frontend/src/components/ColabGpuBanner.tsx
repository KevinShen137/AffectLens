import React, { useEffect, useState } from 'react'
import { Check, Loader2, Plus, Power, Radio, Square } from 'lucide-react'
import type { ColabPoolSnapshot } from '../types/analysis'

interface Props {
  pool: ColabPoolSnapshot | null
  colabModeSelected: boolean
  onRelease: (force: boolean) => Promise<void>
  onToggleReleaseAfterQueue: (enabled: boolean) => Promise<void>
  onUploadNextVideo: () => void
  onStopHunter?: () => Promise<void>
}

function fmtMmSs(totalSec?: number | null): string {
  if (totalSec == null || totalSec < 0 || !Number.isFinite(totalSec)) return '--:--'
  const sec = Math.floor(totalSec)
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
  }
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export const ColabGpuBanner: React.FC<Props> = ({
  pool,
  colabModeSelected,
  onRelease,
  onToggleReleaseAfterQueue,
  onUploadNextVideo,
  onStopHunter,
}) => {
  const [releasing, setReleasing] = useState(false)
  const [togglingAfter, setTogglingAfter] = useState(false)

  // Snapshots arrive every few seconds; tick locally in between so the clocks run smoothly.
  const billing = pool != null && pool.state !== 'offline'
  const [sinceSnapshot, setSinceSnapshot] = useState(0)
  useEffect(() => {
    setSinceSnapshot(0)
    if (!billing) return
    const id = window.setInterval(() => setSinceSnapshot((n) => n + 1), 1000)
    return () => window.clearInterval(id)
  }, [pool, billing])

  if (!pool) return null

  const waitingCount = pool.queue.filter((q) => q.status === 'queued').length

  const handleManualRelease = async (force: boolean) => {
    if (
      force &&
      !window.confirm(
        '确认强制中止当前正在运行的云端任务（并取消排队），立刻释放 Google Colab GPU 停止计费吗？（已上传原视频保留，随时可免重传重试）',
      )
    ) {
      return
    }
    setReleasing(true)
    try {
      await onRelease(force)
    } finally {
      setReleasing(false)
    }
  }

  const handleToggleAfterQueue = async (next: boolean) => {
    setTogglingAfter(true)
    try {
      await onToggleReleaseAfterQueue(next)
    } finally {
      setTogglingAfter(false)
    }
  }

  const tier = pool.gpu_tier || 'A100'
  const uptime = fmtMmSs(pool.uptime_sec > 0 ? pool.uptime_sec + sinceSnapshot : pool.uptime_sec)

  // 1. Idle but billing: the only filled strip in the product, so it cannot be mistaken for anything else.
  if (pool.state === 'idle_warm') {
    const left =
      pool.idle_seconds_remaining == null
        ? null
        : Math.max(0, pool.idle_seconds_remaining - sinceSnapshot)
    const leftPct =
      left == null
        ? 100
        : Math.min(100, (left / Math.max(1, pool.idle_timeout_minutes * 60)) * 100)
    return (
      <div role="alert" className="relative bg-bill text-act-ink">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-2">
          <div className="flex min-w-0 flex-wrap items-center gap-x-6 gap-y-1">
            <span className="text-sm font-bold">Colab {tier} 空闲中，仍在计费</span>
            <span className="num text-xs">
              已开机 <strong className="text-sm">{uptime}</strong>
            </span>
            <span
              className="num text-xs"
              title="关闭全部网页 20 秒后，或退出后端时，也会强制释放"
            >
              <strong className="text-sm">{fmtMmSs(left)}</strong> 后自动释放
            </span>
            <span className="num hidden text-xs 2xl:inline">
              已完成 {pool.jobs_completed} 个视频，模型已缓存，可直接续传
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onUploadNextVideo}
              className="btn border-act-ink/50 bg-transparent text-act-ink hover:not-disabled:border-act-ink hover:not-disabled:bg-act-ink/10 hover:not-disabled:text-act-ink"
            >
              <Plus className="h-3.5 w-3.5" />
              继续上传，复用此显卡
            </button>
            <button
              type="button"
              disabled={releasing}
              onClick={() => handleManualRelease(false)}
              className="btn border-act-ink bg-act-ink px-4 font-bold text-bill hover:not-disabled:border-black hover:not-disabled:bg-black hover:not-disabled:text-bill"
            >
              {releasing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Power className="h-3.5 w-3.5" />}
              {releasing ? '正在释放…' : '立即释放显卡，停止计费'}
            </button>
          </div>
        </div>
        <div className="absolute inset-x-0 bottom-0 h-[3px] bg-act-ink/20" aria-hidden="true">
          <div
            className="h-full bg-act-ink transition-[width] duration-1000 ease-linear"
            style={{ width: `${leftPct}%` }}
          />
        </div>
      </div>
    )
  }

  // 2. Busy or provisioning: billing with a purpose. Yellow text and rule, no fill.
  if (pool.state === 'busy' || pool.state === 'provisioning') {
    const provisioning = pool.state === 'provisioning'
    return (
      <div className="border-t-2 border-bill bg-panel">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-1.5">
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-6 gap-y-1 text-xs">
            <span className="inline-flex items-center gap-2 font-bold text-bill">
              {provisioning && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {provisioning ? `正在申请 Colab ${tier}` : `Colab ${tier} 运行中，计费中`}
            </span>
            {pool.uptime_sec > 0 && <span className="num text-ink-2">已开机 {uptime}</span>}
            <span className="num text-ink-2">
              1 个运行{waitingCount > 0 ? `，${waitingCount} 个排队` : ''}
            </span>
            <span
              className="min-w-0 max-w-[52ch] truncate text-dim"
              title={
                provisioning
                  ? '申请不到时自动转本机运行，不会降级到 T4'
                  : pool.keep_alive_mode
                    ? `跑完后显卡保持暖机以便续传，可在此手动释放。闲置 ${pool.idle_timeout_minutes} 分钟、关闭网页或退出服务时自动释放`
                    : '单次模式，跑完自动释放'
              }
            >
              {provisioning
                ? '申请不到会自动转本机，不降级 T4'
                : `${pool.current_job_title || '分析中'}${pool.keep_alive_mode ? '' : '（跑完自动释放）'}`}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {pool.keep_alive_mode && (
              <label className="mr-2 inline-flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                <input
                  type="checkbox"
                  disabled={togglingAfter}
                  checked={pool.release_after_queue}
                  onChange={(e) => handleToggleAfterQueue(e.target.checked)}
                />
                队列跑完后自动释放
              </label>
            )}
            <button type="button" onClick={onUploadNextVideo} className="btn btn-sm">
              <Plus className="h-3.5 w-3.5" />
              上传下一个视频
            </button>
            <button
              type="button"
              disabled={releasing}
              onClick={() => handleManualRelease(true)}
              className="btn btn-sm btn-danger"
            >
              {releasing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Power className="h-3.5 w-3.5" />}
              强制中止并释放
            </button>
          </div>
        </div>
      </div>
    )
  }

  // 3. Releasing: still billing until Google confirms.
  if (pool.state === 'releasing') {
    return (
      <div role="status" className="flex items-center gap-2 border-t-2 border-bill bg-panel px-4 py-2 text-xs text-bill">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        正在停止 Colab 并确认显卡已释放…
      </div>
    )
  }

  // 4. Offline, but standalone A100 hunter daemon is actively polling for inventory.
  if (pool.hunter && pool.hunter.state === 'hunting') {
    return (
      <div className="border-t border-bill/60 bg-panel">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1.5 px-4 py-1.5 text-xs">
          <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
            <span className="inline-flex items-center gap-1.5 font-bold text-bill">
              <Radio className="h-3.5 w-3.5 animate-pulse" />
              持续自动抢 Colab {pool.hunter.target_tier} 中（当前零计费）
            </span>
            <span className="num text-ink-2">第 {pool.hunter.attempts} 次尝试</span>
            {pool.hunter.next_retry_in_sec > 0 && (
              <span className="num text-dim">{pool.hunter.next_retry_in_sec}s 后重试</span>
            )}
            <span className="text-2xs text-mute">抢到后会响铃通知并自动锁定暖机，绝不降级 T4/L4</span>
          </div>
          {onStopHunter && (
            <button type="button" onClick={onStopHunter} className="btn btn-sm btn-danger">
              <Square className="h-3 w-3" />
              停止抢卡
            </button>
          )}
        </div>
      </div>
    )
  }

  // 5. Offline: one quiet line that confirms nothing is billing.
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t border-line bg-ground px-4 py-1.5 text-2xs text-dim">
      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
        <span className="inline-flex items-center gap-1.5 text-ok">
          <Check className="h-3.5 w-3.5" />
          云端显卡已释放，当前零计费
        </span>
        {pool.last_notice && <span className="min-w-0 max-w-[70ch] truncate" title={pool.last_notice}>{pool.last_notice}</span>}
      </div>
      <span className="num">
        闲置 {pool.idle_timeout_minutes} 分钟、关闭网页或退出后端时自动释放
      </span>
    </div>
  )
}
