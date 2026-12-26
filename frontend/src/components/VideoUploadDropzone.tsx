import React, { useEffect, useRef, useState } from 'react'
import { Loader2, Plus, Settings, Square, Trash2, X } from 'lucide-react'
import type { ColabPoolSnapshot, SessionMetadata, SettingsResponse } from '../types/analysis'
import { ASR_PROVIDER_LABELS, PROVIDER_LABELS, formatVisionVerifyLabel } from '../utils/format'
import { ColabHunterPanel } from './ColabHunterPanel'

interface Props {
  settingsData: SettingsResponse | null
  activeJob: SessionMetadata | null
  colabPool?: ColabPoolSnapshot | null
  onRefreshColabPool?: () => Promise<ColabPoolSnapshot | null>
  onReleaseColabGpu?: (force: boolean) => Promise<void>
  showQueueUploader?: boolean
  onToggleQueueUploader?: () => void
  onPrepare: (params: {
    file: File
    title: string
    onUploadProgress: (info: { loaded: number; total: number; pct: number }) => void
    registerAbort: (abort: () => void) => void
  }) => Promise<void>
  onRetry: (sessionId: string) => Promise<void>
  onDismiss: () => void
  onCancelJob: (sessionId: string, cleanupFiles: boolean) => Promise<void>
  onOpenSettings: () => void
}

function formatEta(sec?: number | null): string {
  if (!sec || sec <= 0 || !Number.isFinite(sec)) return ''
  const mins = Math.floor(sec / 60)
  const rem = Math.round(sec % 60)
  return mins > 0 ? `本阶段约剩 ${mins} 分 ${rem} 秒` : `本阶段约剩 ${rem} 秒`
}

export const VideoUploadDropzone: React.FC<Props> = ({
  settingsData,
  activeJob,
  colabPool,
  onRefreshColabPool,
  onReleaseColabGpu,
  showQueueUploader = false,
  onToggleQueueUploader,
  onPrepare,
  onCancelJob,
  onRetry,
  onDismiss,
  onOpenSettings,
}) => {
  const inputRef = useRef<HTMLInputElement>(null)
  const abortUploadRef = useRef<(() => void) | null>(null)
  const [dragging, setDragging] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [title, setTitle] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [uploadPct, setUploadPct] = useState<{ loaded: number; total: number; pct: number } | null>(
    null,
  )
  const [cancelling, setCancelling] = useState(false)
  const [error, setError] = useState('')
  const [nowMs, setNowMs] = useState(() => Date.now())
  const fallbackStartRef = useRef<{ sid: string; ms: number } | null>(null)
  const logBoxRef = useRef<HTMLDivElement>(null)

  const activeSid = activeJob?.session_id || ''
  const activeStatus = activeJob?.status || ''
  const isJobActive = activeStatus === 'queued' || activeStatus === 'processing'

  useEffect(() => {
    if (!isJobActive || !activeSid) {
      fallbackStartRef.current = null
      return
    }
    if (!fallbackStartRef.current || fallbackStartRef.current.sid !== activeSid) {
      fallbackStartRef.current = { sid: activeSid, ms: Date.now() }
    }
    setNowMs(Date.now())
    const id = window.setInterval(() => setNowMs(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [activeSid, isJobActive])

  useEffect(() => {
    const box = logBoxRef.current
    if (box) {
      box.scrollTop = box.scrollHeight
    }
  }, [activeJob?.recent_logs?.length, activeJob?.stage_label])

  const handleFilePick = (file: File) => {
    setSelectedFile(file)
    if (!title) {
      setTitle(file.name.replace(/\.[^.]+$/, ''))
    }
    setError('')
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) handleFilePick(file)
  }

  const handlePrepare = async () => {
    if (!selectedFile) return
    setSubmitting(true)
    setUploadPct({ loaded: 0, total: selectedFile.size, pct: 0 })
    setError('')
    try {
      await onPrepare({
        file: selectedFile,
        title,
        onUploadProgress: (info) => setUploadPct(info),
        registerAbort: (fn) => {
          abortUploadRef.current = fn
        },
      })
      setSelectedFile(null)
      setTitle('')
      setUploadPct(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : '上传或预检失败')
      setUploadPct(null)
    } finally {
      setSubmitting(false)
      abortUploadRef.current = null
    }
  }

  const handleCancelActiveJob = async (cleanupFiles: boolean) => {
    if (!activeJob) return
    if (cleanupFiles && !window.confirm("中止任务并永久删除原视频与相关分析文件？")) return
    setCancelling(true)
    try {
      await onCancelJob(activeJob.session_id, cleanupFiles)
    } finally {
      setCancelling(false)
    }
  }

  const fileSizeMb = selectedFile ? selectedFile.size / (1024 * 1024) : 0
  const fileSizeText =
    fileSizeMb >= 1024 ? `${(fileSizeMb / 1024).toFixed(2)} GB` : `${fileSizeMb.toFixed(1)} MB`

  const dropArea = (large: boolean) => (
    <div
      role="button"
      tabIndex={0}
      aria-label="选择视频文件"
      data-on={dragging || Boolean(selectedFile)}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => !submitting && inputRef.current?.click()}
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget || (e.key !== 'Enter' && e.key !== ' ')) return
        e.preventDefault()
        if (!submitting) inputRef.current?.click()
      }}
      className={`reticle flex cursor-pointer flex-col justify-end ${large ? 'aspect-video max-h-[52vh] w-full p-8' : 'min-h-28 p-5'}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/mp4,video/quicktime,video/webm,video/x-matroska,.mp4,.mov,.webm,.mkv,.avi"
        className="hidden"
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) handleFilePick(f)
        }}
      />
      {selectedFile ? (
        <>
          <span className={`font-bold break-all text-ink ${large ? 'text-xl' : 'text-sm'}`}>{selectedFile.name}</span>
          <span className="num mt-1 text-xs text-dim">{fileSizeText}，点击可更换</span>
        </>
      ) : (
        <>
          <span className={`font-bold text-ink ${large ? 'text-2xl' : 'text-sm'}`}>
            {dragging ? '松开即可载入' : large ? '把视频拖到这里' : '把下一个视频拖到这里，或点击选择'}
          </span>
          {large && (
            <span className="mt-2 text-[13px] text-dim">
              或点击选择文件。支持 MP4、MOV、WebM、MKV，横屏、竖屏和连麦分屏都可以。
            </span>
          )}
        </>
      )}
    </div>
  )

  const uploadControls = (submitLabel: string) => (
    <div className="space-y-3">
      <label className="block">
        <span className="field-label">任务名称</span>
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          disabled={submitting}
          placeholder="例如：候选人终面复盘"
          className="field w-full"
        />
      </label>

      {submitting && uploadPct && (
        <div role="status">
          <div className="num flex justify-between gap-4 text-xs text-ink-2">
            <span>
              {uploadPct.pct >= 100
                ? '上传完成，正在扫描人脸（约 3 秒）'
                : `正在上传 ${(uploadPct.loaded / (1024 * 1024)).toFixed(1)} / ${(uploadPct.total / (1024 * 1024)).toFixed(1)} MB`}
            </span>
            <span>{uploadPct.pct}%</span>
          </div>
          <div className="mt-2 h-1 bg-line">
            <div className="h-full bg-act transition-[width] duration-150" style={{ width: `${uploadPct.pct}%` }} />
          </div>
        </div>
      )}

      {error && <p role="alert" className="text-xs text-crit">{error}</p>}

      <div className="flex flex-wrap gap-2">
        <button type="button" disabled={submitting} onClick={handlePrepare} className="btn btn-primary flex-1">
          {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          {submitting ? '上传并识别人物…' : submitLabel}
        </button>
        {submitting ? (
          <button type="button" onClick={() => abortUploadRef.current?.()} className="btn btn-danger">
            <Square className="h-3 w-3" />
            取消上传
          </button>
        ) : (
          <button type="button" onClick={() => setSelectedFile(null)} className="btn">
            取消
          </button>
        )}
      </div>
    </div>
  )

  const failed = activeStatus === 'failed' || activeStatus === 'interrupted'
  if (activeJob && (isJobActive || failed)) {
    const etaStr = formatEta(activeJob.eta_seconds)
    const parsedStartedMs = activeJob.started_at ? Date.parse(activeJob.started_at) : NaN
    const baseStartMs = Number.isFinite(parsedStartedMs)
      ? parsedStartedMs
      : fallbackStartRef.current?.ms || nowMs
    const elapsedSec = Math.max(0, Math.floor((nowMs - baseStartMs) / 1000))
    const elapsedStr = `${String(Math.floor(elapsedSec / 60)).padStart(2, '0')}:${String(elapsedSec % 60).padStart(2, '0')}`
    const isColabJob =
      activeJob.provider === 'colab_gpu' ||
      activeJob.stage_label.includes('Colab') ||
      (activeJob.recent_logs || []).some((l) => l.includes('Colab'))

    const stages = isColabJob
      ? [
          { min: 0, max: 6, name: '本机压缩视频' },
          { min: 6, max: 9, name: '申请或复用 GPU' },
          { min: 9, max: 21, name: '分片上传' },
          { min: 21, max: 46, name: '部署模型与语音转写' },
          { min: 46, max: 94, name: '微表情与视觉精核' },
          { min: 94, max: 101, name: '回传与备份' },
        ]
      : [
          { min: 0, max: 20, name: '语音转写与声纹' },
          { min: 20, max: 72, name: '人物追踪' },
          { min: 72, max: 88, name: '微表情与言行比对' },
          { min: 88, max: 101, name: '心理与可信度推理' },
        ]

    const logs = activeJob.recent_logs && activeJob.recent_logs.length > 0
      ? activeJob.recent_logs
      : [`[${elapsedStr}] ${activeJob.stage_label}`]

    return (
      <div className="mx-auto max-w-[1400px] px-4 py-6">
        <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3">
          <div className="min-w-0 flex-1">
            <h1 className="truncate text-xl font-bold text-ink" title={activeJob.title}>{activeJob.title}</h1>
            <p className={`mt-1 text-[13px] ${failed ? 'text-crit' : 'text-dim'}`}>
              {failed ? '分析没有完成' : activeStatus === 'queued' ? '排队中' : '正在分析'}
              {isColabJob && !failed && '，在 Colab GPU 上运行'}
            </p>
          </div>
          <div className="num text-right">
            <div className="text-3xl leading-none font-bold text-ink">{activeJob.progress.toFixed(1)}%</div>
            {!failed && (
              <div className="mt-1.5 text-xs text-dim">
                已用 {elapsedStr}{etaStr && `，${etaStr}`}
              </div>
            )}
          </div>
        </div>

        <div className="mt-4 h-1 bg-line">
          <div
            className={`h-full transition-[width] duration-300 ${failed ? 'bg-crit' : 'bg-act'}`}
            style={{ width: `${Math.max(1, activeJob.progress)}%` }}
          />
        </div>

        <div className="mt-6 grid gap-px overflow-hidden rounded-ctl border border-line bg-line lg:grid-cols-[300px_1fr]">
          <ol className="bg-panel py-2">
            {stages.map((stage, i) => {
              const done = activeJob.progress >= stage.max
              const active = activeJob.progress >= stage.min && !done
              const inner = Math.round(((activeJob.progress - stage.min) / (stage.max - stage.min)) * 100)
              return (
                <li
                  key={stage.name}
                  aria-current={active ? 'step' : undefined}
                  className={`num grid grid-cols-[20px_1fr_auto] items-baseline gap-2 px-4 py-2.5 text-[13px] ${
                    active ? 'bg-raised font-bold text-ink' : done ? 'text-ink-2' : 'text-mute'
                  }`}
                >
                  <span className="text-2xs">{i + 1}</span>
                  <span>
                    {stage.name}
                    {active && <span className="mt-0.5 block text-2xs leading-relaxed font-normal text-dim">{activeJob.stage_label}</span>}
                  </span>
                  <span className={`text-2xs ${done ? 'text-ok' : failed && active ? 'text-crit' : ''}`}>
                    {done ? '完成' : active ? (failed ? '中断' : `${inner}%`) : ''}
                  </span>
                </li>
              )
            })}
          </ol>

          <div className="flex min-w-0 flex-col bg-well">
            <div className="num flex items-center justify-between border-b border-line px-4 py-2 text-2xs text-dim">
              <h2>执行日志</h2>
              <span>{logs.length} 条</span>
            </div>
            <div ref={logBoxRef} className="num h-72 overflow-y-auto px-4 py-3 text-xs leading-[1.8]">
              {logs.map((line, idx) => {
                const isLatest = idx === logs.length - 1
                const isWarn = line.includes('⚠️') || line.includes('暂不可用')
                const isErr = line.includes('❌') || line.includes('失败')
                const isOk = line.includes('✅') || line.includes('完成')
                return (
                  <div
                    key={`${idx}-${line.slice(0, 20)}`}
                    className={`break-words ${
                      isErr ? 'text-crit' : isWarn ? 'text-warn' : isOk ? 'text-ok' : isLatest ? 'text-ink' : 'text-dim'
                    }`}
                  >
                    {line}
                  </div>
                )
              })}
            </div>
          </div>
        </div>

        {failed ? (
          <div className="mt-5 flex flex-wrap items-start justify-between gap-4">
            <p role="alert" className="max-h-36 max-w-[80ch] min-w-0 flex-1 overflow-auto text-[13px] leading-relaxed break-words text-crit">
              {activeJob.error_message || activeJob.stage_label}
            </p>
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={onDismiss} className="btn">返回载入页</button>
              <button type="button" onClick={onOpenSettings} className="btn">更改分析设置</button>
              {activeJob.has_source_video && (
                <button
                  type="button"
                  disabled={submitting}
                  className="btn btn-primary"
                  onClick={async () => {
                    setSubmitting(true)
                    try { await onRetry(activeSid) } finally { setSubmitting(false) }
                  }}
                >
                  {submitting ? '正在恢复…' : '重试（不用重新上传）'}
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            {colabPool && colabPool.queue.length > 0 && (
              <section className="panel mt-4 overflow-hidden">
                <div className="panel-head">
                  <h2 className="panel-title">
                    云端队列 <span className="num ml-1 text-2xs font-normal text-dim">{colabPool.queue.length} 个，依次使用同一张显卡</span>
                  </h2>
                </div>
                <ul className="divide-y divide-line">
                  {colabPool.queue.map((item) => (
                    <li key={item.session_id} className="flex min-h-11 items-center gap-4 px-4 py-1.5 text-xs">
                      <span className="num w-4 text-dim">{item.queue_position}</span>
                      <span className="min-w-0 flex-1 truncate text-ink">{item.title}</span>
                      <span className="num text-dim">
                        {item.status === 'processing' ? `运行中 ${item.progress.toFixed(0)}%` : '等待中'}
                      </span>
                      {item.status === 'queued' && (
                        <button type="button" onClick={() => onCancelJob(item.session_id, false)} className="btn btn-sm">
                          移出队列
                        </button>
                      )}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {showQueueUploader && (
              <section className="panel mt-4 p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="panel-title">上传下一个视频</h2>
                  {onToggleQueueUploader && (
                    <button type="button" onClick={onToggleQueueUploader} className="btn btn-quiet btn-icon" aria-label="收起">
                      <X className="h-4 w-4" />
                    </button>
                  )}
                </div>
                <div className={selectedFile ? 'grid gap-4 md:grid-cols-2' : ''}>
                  {dropArea(false)}
                  {selectedFile && uploadControls('上传并加入队列')}
                </div>
              </section>
            )}

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              {onToggleQueueUploader && !showQueueUploader ? (
                <button type="button" onClick={onToggleQueueUploader} className="btn">
                  <Plus className="h-3.5 w-3.5" />
                  上传下一个视频
                </button>
              ) : (
                <span />
              )}
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={cancelling}
                  onClick={() => handleCancelActiveJob(false)}
                  className="btn"
                  title="保留原视频，之后可直接重试"
                >
                  <Square className="h-3 w-3" />
                  {cancelling ? '正在中止…' : '中止，保留视频'}
                </button>
                <button type="button" disabled={cancelling} onClick={() => handleCancelActiveJob(true)} className="btn btn-danger">
                  <Trash2 className="h-3.5 w-3.5" />
                  中止并删除视频
                </button>
              </div>
            </div>

            <p className="mt-5 max-w-[80ch] text-xs leading-relaxed text-mute">
              {isColabJob
                ? '视频会先在本机压缩再分片上传，这一步不占用 GPU 计费。跑完后显卡保持暖机，可继续上传；用完请在顶部释放。'
                : '可以关闭或刷新网页，后台会继续分析并保存结果，重新打开时自动恢复进度。'}
            </p>
          </>
        )}
      </div>
    )
  }

  const s = settingsData?.settings
  const pipeline = !s
    ? []
    : s.compute_target === 'colab'
      ? [
          { name: '算力', value: `Colab ${s.colab_gpu_tier}，${s.analysis_fps} FPS` },
          {
            name: '模型',
            value:
              s.colab_vlm_model === 'auto'
                ? '按显存自动匹配 32B / 7B'
                : s.colab_vlm_model === 'use_stage3_api'
                  ? `Colab 提取，${s.llm_provider} 推理`
                  : s.colab_vlm_model,
          },
          {
            name: '跑完后',
            value: `${s.colab_keep_alive_mode ? '显卡保持暖机，手动释放' : '自动释放显卡'}${s.gdrive_auto_backup ? '，存 Google 云盘' : ''}`,
          },
          { name: '缺卡时', value: s.colab_fallback_to_local ? '自动转本机，不降级 T4' : '停止并提示' },
        ]
      : [
          { name: '语音', value: ASR_PROVIDER_LABELS[s.asr_provider] || s.asr_provider },
          { name: '视觉', value: formatVisionVerifyLabel(s.vision_verify_mode, s.analysis_fps) },
          { name: '推理', value: PROVIDER_LABELS[s.llm_provider] || s.llm_provider },
        ]

  return (
    <div className="mx-auto max-w-[1400px] px-4 py-8 xl:py-12">
      <h1 className="text-2xl font-bold text-ink">载入一段对话视频</h1>
      <p className="mt-2 max-w-[68ch] text-[13px] leading-relaxed text-dim">
        逐句比对说了什么、怎么说、脸上发生了什么，标出言行不一致的时刻。
      </p>

      <div className="mt-6 grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
        <div className="space-y-5">
          {dropArea(true)}
          {onRefreshColabPool && onReleaseColabGpu && (
            <ColabHunterPanel
              pool={colabPool ?? null}
              onRefreshPool={onRefreshColabPool}
              onReleaseGpu={onReleaseColabGpu}
            />
          )}
        </div>

        <div className="space-y-6">
          {selectedFile && uploadControls('上传并识别人物')}

          {s && (
            <section>
              <div className="flex items-center justify-between border-b border-line-2 pb-2">
                <h2 className="text-[13px] font-bold text-ink">当前分析方案</h2>
                <button type="button" onClick={onOpenSettings} className="btn btn-sm btn-quiet">
                  <Settings className="h-3.5 w-3.5" />
                  更改
                </button>
              </div>
              <dl className="num divide-y divide-line">
                {pipeline.map((row) => (
                  <div key={row.name} className="grid grid-cols-[52px_1fr] gap-3 py-2.5 text-xs leading-relaxed">
                    <dt className="text-dim">{row.name}</dt>
                    <dd className="text-ink-2">{row.value}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}

          <section>
            <h2 className="border-b border-line-2 pb-2 text-[13px] font-bold text-ink">接下来</h2>
            <ol className="num mt-1 text-xs leading-relaxed text-ink-2">
              {['扫描人脸，约 3 秒', '你确认有几个人在讲话，合并重复的侧脸', '开始分析，完成后自动打开研判台'].map((t, i) => (
                <li key={t} className="grid grid-cols-[52px_1fr] gap-3 py-1.5">
                  <span className="text-dim">{i + 1}</span>
                  {t}
                </li>
              ))}
            </ol>
          </section>
        </div>
      </div>
    </div>
  )
}
