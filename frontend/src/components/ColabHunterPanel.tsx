import React, { useEffect, useRef, useState } from 'react'
import { Bell, ChevronDown, ChevronUp, Cpu, Loader2, Power, Radio, Square } from 'lucide-react'
import type { ColabHunterSnapshot, ColabPoolSnapshot } from '../types/analysis'
import { startColabHunter, stopColabHunter } from '../api/client'

interface Props {
  pool: ColabPoolSnapshot | null
  onRefreshPool: () => Promise<ColabPoolSnapshot | null>
  onReleaseGpu: (force: boolean) => Promise<void>
}

function fmtElapsed(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
}

function playAcquiredChime(): void {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    if (!AudioCtx) return
    const ctx = new AudioCtx()
    const now = ctx.currentTime
    const notes = [880, 1174.66]
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = 'sine'
      osc.frequency.setValueAtTime(freq, now + idx * 0.14)
      gain.gain.setValueAtTime(0.001, now + idx * 0.14)
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.14 + 0.02)
      gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.14 + 0.28)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start(now + idx * 0.14)
      osc.stop(now + idx * 0.14 + 0.3)
    })
  } catch {
    // ignore autoplay restriction
  }
}

export const ColabHunterPanel: React.FC<Props> = ({ pool, onRefreshPool, onReleaseGpu }) => {
  const hunter: ColabHunterSnapshot | undefined = pool?.hunter
  const [targetTier, setTargetTier] = useState<'A100' | 'H100'>('A100')
  const [highMem, setHighMem] = useState(true)
  const [intervalSec, setIntervalSec] = useState(20)
  const [autoPrewarm, setAutoPrewarm] = useState(true)
  const [busyAction, setBusyAction] = useState(false)
  const [showLogs, setShowLogs] = useState(false)
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)
  const prevStateRef = useRef<string>('idle')

  const isHunting = hunter?.state === 'hunting'
  const isPrewarming = hunter?.state === 'prewarming'
  const hasWarmGpu = pool?.state === 'idle_warm' || pool?.state === 'busy'
  const isAcquired = (hunter?.state === 'acquired' || isPrewarming) && hasWarmGpu

  // Smooth local 1s ticker while hunting
  useEffect(() => {
    setTick(0)
    if (!isHunting && !isPrewarming) return
    const id = window.setInterval(() => setTick((t) => t + 1), 1000)
    return () => window.clearInterval(id)
  }, [hunter?.attempts, hunter?.next_retry_in_sec, isHunting, isPrewarming])

  // Notify user (audio chime + browser notification) the exact moment an A100 is locked!
  useEffect(() => {
    const curr = hunter?.state || 'idle'
    const prev = prevStateRef.current
    prevStateRef.current = curr
    if ((prev === 'hunting' || prev === 'prewarming') && (curr === 'acquired' || curr === 'prewarming') && prev === 'hunting') {
      playAcquiredChime()
      if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
        try {
          new Notification(`Colab ${hunter?.acquired_tier || 'A100'} 已抢到！`, {
            body: '云端显卡已锁定暖机待命，现在可以直接上传视频开始满血分析（不用时记得手动释放）。',
          })
        } catch {
          // ignore
        }
      }
    }
  }, [hunter?.state, hunter?.acquired_tier])

  // Auto-open logs while hunting
  useEffect(() => {
    if (isHunting || isPrewarming) setShowLogs(true)
  }, [isHunting, isPrewarming])

  const handleToggleHunt = async () => {
    setBusyAction(true)
    setError('')
    try {
      if (isHunting || isPrewarming) {
        await stopColabHunter()
      } else {
        if (typeof Notification !== 'undefined' && Notification.permission === 'default') {
          Notification.requestPermission().catch(() => {})
        }
        await startColabHunter({
          target_tier: targetTier,
          high_mem: highMem,
          interval_sec: intervalSec,
          auto_prewarm: autoPrewarm,
        })
      }
      await onRefreshPool()
    } catch (e) {
      setError(e instanceof Error ? e.message : '操作失败')
    } finally {
      setBusyAction(false)
    }
  }

  const nextCountdown = isHunting ? Math.max(0, (hunter?.next_retry_in_sec || 0) - tick) : 0
  const elapsed = (isHunting || isPrewarming) ? (hunter?.elapsed_sec || 0) + tick : 0

  return (
    <section
      className={`panel overflow-hidden ${
        isAcquired
          ? 'border-ok/60'
          : isHunting || isPrewarming
            ? 'border-bill/60'
            : ''
      }`}
    >
      <div className="panel-head">
        <div className="flex min-w-0 items-center gap-2">
          <Cpu className={`h-4 w-4 shrink-0 ${isAcquired ? 'text-ok' : isHunting || isPrewarming ? 'text-bill' : 'text-dim'}`} />
          <h2 className="panel-title">A100 持续自动抢卡</h2>
          <span className="text-2xs text-mute">独立工具 · 抢到再传视频</span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {isHunting && (
            <span className="num inline-flex items-center gap-1.5 rounded-[2px] border border-bill/40 bg-bill/10 px-2 py-0.5 text-2xs font-bold text-bill">
              <Radio className="h-3 w-3 animate-pulse" />
              抢卡中 · 第 {hunter?.attempts || 0} 次
            </span>
          )}
          {isPrewarming && (
            <span className="num inline-flex items-center gap-1.5 rounded-[2px] border border-ok/40 bg-ok/10 px-2 py-0.5 text-2xs font-bold text-ok">
              <Loader2 className="h-3 w-3 animate-spin" />
              已抢到 {hunter?.acquired_tier} · 预热中
            </span>
          )}
          {!isPrewarming && hasWarmGpu && (
            <span className="num inline-flex items-center gap-1 rounded-[2px] bg-ok/15 px-2 py-0.5 text-2xs font-bold text-ok">
              {pool?.gpu_tier || 'A100'} 已锁定待命
            </span>
          )}
        </div>
      </div>

      <div className="space-y-3 p-4">
        {hasWarmGpu ? (
          <div className="space-y-2.5">
            <div className="rounded-ctl border border-ok/40 bg-ok/10 px-3 py-2.5 text-xs leading-relaxed text-ink">
              <div className="font-bold text-ok">
                Colab {pool?.gpu_tier || 'A100'} 已就绪并锁定！直接把视频拖到左侧即可满配开跑
              </div>
              <div className="mt-1 text-2xs text-ink-2">
                自动启用发烧视觉栈：<strong>OpenGraphAU Swin-Base (41-AU) + SMIRK CVPR 2024 3D 表情 + EmotiEffLib B2 + 478 点全脸网格</strong>。
                {hunter?.prewarm_status && (
                  <span className="mt-1 block text-dim">{hunter.prewarm_status}</span>
                )}
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="num text-2xs text-dim">
                当前正在计费，不用时请及时释放（闲置 {pool?.idle_timeout_minutes ?? 30} 分钟或关闭网页也会自动释放）
              </span>
              <button
                type="button"
                onClick={() => onReleaseGpu(pool?.state === 'busy')}
                className="btn btn-sm btn-danger"
              >
                <Power className="h-3.5 w-3.5" />
                立即释放显卡
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <div className="seg" role="group" aria-label="抢卡目标">
                  <button
                    type="button"
                    disabled={isHunting}
                    aria-pressed={targetTier === 'A100'}
                    onClick={() => setTargetTier('A100')}
                  >
                    仅抢 A100
                  </button>
                  <button
                    type="button"
                    disabled={isHunting}
                    aria-pressed={targetTier === 'H100'}
                    onClick={() => setTargetTier('H100')}
                  >
                    H100→A100
                  </button>
                </div>

                <select
                  disabled={isHunting}
                  value={intervalSec}
                  onChange={(e) => setIntervalSec(Number(e.target.value))}
                  aria-label="重试间隔"
                  className="field num !h-8 !py-0 text-xs disabled:opacity-50"
                >
                  <option value={15}>每 15 秒重试</option>
                  <option value={20}>每 20 秒重试</option>
                  <option value={30}>每 30 秒重试</option>
                  <option value={60}>每 60 秒重试</option>
                </select>
              </div>

              <button
                type="button"
                disabled={busyAction}
                onClick={handleToggleHunt}
                className={`btn ${isHunting ? 'btn-danger' : 'btn-primary'}`}
              >
                {busyAction ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : isHunting ? (
                  <Square className="h-3 w-3" />
                ) : (
                  <Bell className="h-3.5 w-3.5" />
                )}
                {isHunting ? '停止抢卡' : `开启持续抢 ${targetTier}`}
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-ink-2">
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  disabled={isHunting}
                  checked={highMem}
                  onChange={(e) => setHighMem(e.target.checked)}
                />
                优先 High-RAM（缺货同轮试标准卡）
              </label>
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  disabled={isHunting}
                  checked={autoPrewarm}
                  onChange={(e) => setAutoPrewarm(e.target.checked)}
                />
                抢到后自动预热发烧模型（OpenGraphAU + SMIRK 3D）
              </label>
            </div>

            {isHunting && (
              <div className="num flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-bill/35 bg-well px-3 py-2 text-xs">
                <span className="text-bill">
                  持续请求 {hunter?.target_tier} 中（绝不降级 T4/L4）· 已尝试 {hunter?.attempts || 0} 次 · 已耗时 {fmtElapsed(elapsed)}
                </span>
                <span className="text-dim">
                  {nextCountdown > 0 ? `${nextCountdown}s 后再次抢卡` : '正在向 Google Colab 请求库存…'}
                </span>
              </div>
            )}

            {(error || (hunter?.state === 'error' && hunter.last_error)) && (
              <p role="alert" className="text-xs text-crit">
                {error || hunter?.last_error}
              </p>
            )}
          </>
        )}

        {hunter && hunter.logs.length > 0 && (
          <div className="border-t border-line pt-2">
            <button
              type="button"
              onClick={() => setShowLogs((v) => !v)}
              className="flex w-full items-center justify-between text-2xs text-dim hover:text-ink"
            >
              <span>抢卡实时日志（{hunter.logs.length} 条）</span>
              {showLogs ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
            {showLogs && (
              <div className="num mt-2 max-h-36 overflow-y-auto rounded-ctl border border-line bg-well px-3 py-2 text-2xs leading-[1.7] text-dim">
                {hunter.logs.map((line, i) => (
                  <div
                    key={`${i}-${line.slice(0, 16)}`}
                    className={
                      line.includes('🎉') || line.includes('✅')
                        ? 'text-ok'
                        : line.includes('❌')
                          ? 'text-crit'
                          : i === hunter.logs.length - 1
                            ? 'text-ink'
                            : ''
                    }
                  >
                    {line}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  )
}
