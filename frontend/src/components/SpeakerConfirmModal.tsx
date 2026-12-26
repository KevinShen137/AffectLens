import React, { useEffect, useMemo, useState } from 'react'
import { Loader2, Plus, Trash2 } from 'lucide-react'
import { Modal } from './Modal'
import type {
  ASRProvider,
  ColabGPUTier,
  ColabPoolSnapshot,
  ComputeTarget,
  ConfirmedSpeakerGroup,
  LLMProvider,
  PersonSummary,
  SettingsResponse,
  SpeakerDiscoveryResult,
  VisionVerifyMode,
} from '../types/analysis'
import { getCropUrl } from '../api/client'
import {
  ASR_PROVIDER_LABELS,
  PROVIDER_LABELS,
  VISION_VERIFY_LABELS,
  formatTime,
  formatVisionVerifyLabel,
} from '../utils/format'

interface CandidateCard {
  id: string
  label: string
  sublabel: string
  thumbnails: string[]
}

interface Props {
  mode: 'prepare' | 'merge'
  sessionId: string
  title: string
  discovery?: SpeakerDiscoveryResult | null
  existingPersons?: PersonSummary[]
  settingsData: SettingsResponse | null
  colabPool?: ColabPoolSnapshot | null
  onClose: () => void
  onConfirmPrepare?: (payload: {
    confirmed_speakers: ConfirmedSpeakerGroup[]
    expected_speaker_count: number
    compute_target: ComputeTarget
    colab_gpu_tier: ColabGPUTier
    colab_vlm_model: string
    gdrive_auto_backup: boolean
    asr_provider: ASRProvider
    vision_verify_mode: VisionVerifyMode
    llm_provider: LLMProvider
    analysis_fps: number
    focus_context: string
  }) => Promise<void>
  onConfirmMerge?: (groups: ConfirmedSpeakerGroup[], reanalyzeLlm: boolean) => Promise<void>
}

export const SpeakerConfirmModal: React.FC<Props> = ({
  mode,
  sessionId,
  title,
  discovery,
  existingPersons = [],
  settingsData,
  colabPool,
  onClose,
  onConfirmPrepare,
  onConfirmMerge,
}) => {
  const candidates: CandidateCard[] = useMemo(() => {
    if (mode === 'prepare' && discovery) {
      return discovery.clusters.map((c) => ({
        id: c.cluster_id,
        label: `${c.cluster_id}　${c.spatial_hint}`,
        sublabel: `抽样出现 ${c.sample_count} 次，清晰度 ${Math.round(c.avg_quality * 100)}%`,
        thumbnails: c.thumbnails,
      }))
    }
    return existingPersons.map((p) => ({
      id: p.person_id,
      label: p.display_name,
      sublabel: `发言 ${p.utterance_count} 句，微表情 ${p.micro_expression_count}，清晰度 ${Math.round(p.frontal_quality_avg * 100)}%`,
      thumbnails: p.avatar_crop ? [p.avatar_crop] : [],
    }))
  }, [mode, discovery, existingPersons])

  const initialCount = useMemo(() => {
    if (mode === 'prepare' && discovery) {
      return Math.max(1, Math.min(4, discovery.suggested_speaker_count || 1))
    }
    return Math.min(2, Math.max(1, existingPersons.length))
  }, [mode, discovery, existingPersons])

  const [speakerCount, setSpeakerCount] = useState<number>(initialCount)
  const [speakerNames, setSpeakerNames] = useState<string[]>(() =>
    Array.from({ length: 6 }, (_, i) => `主讲人 ${i + 1}`),
  )
  // Map candidateId -> 1..speakerCount, or 0 for "ignore/drop noise face"
  const [assignments, setAssignments] = useState<Record<string, number>>(() => {
    const map: Record<string, number> = {}
    candidates.forEach((c, idx) => {
      if (idx < initialCount) {
        map[c.id] = idx + 1
      } else if (mode === 'merge') {
        // Assign extra fragmented clusters to slot 1 by default or user can re-tag in 1 click
        map[c.id] = (idx % initialCount) + 1
      } else {
        map[c.id] = 0
      }
    })
    return map
  })
  const [lockSpatialZone, setLockSpatialZone] = useState(true)

  const s = settingsData?.settings
  const warmGpuReady = Boolean(colabPool && (colabPool.state === 'idle_warm' || colabPool.state === 'busy'))
  const [computeTarget, setComputeTarget] = useState<ComputeTarget>(() =>
    warmGpuReady ? 'colab' : s?.compute_target || 'local',
  )
  const [colabGpuTier, setColabGpuTier] = useState<ColabGPUTier>(s?.colab_gpu_tier || 'A100')
  const [colabVlmModel, setColabVlmModel] = useState<string>(s?.colab_vlm_model || 'auto')
  const [gdriveAutoBackup, setGdriveAutoBackup] = useState<boolean>(s?.gdrive_auto_backup ?? true)
  const [asrProvider, setAsrProvider] = useState<ASRProvider>(s?.asr_provider || 'local')
  const [visionVerify, setVisionVerify] = useState<VisionVerifyMode>(
    s?.vision_verify_mode || 'local',
  )
  const [llmProvider, setLlmProvider] = useState<LLMProvider>(s?.llm_provider || 'deepseek')
  const [analysisFps, setAnalysisFps] = useState<number>(() => {
    return s?.analysis_fps || 15
  })
  const [focusContext, setFocusContext] = useState('')
  const [reanalyzeLlm, setReanalyzeLlm] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [err, setErr] = useState('')

  useEffect(() => {
    if (!s) return
    setComputeTarget(warmGpuReady ? 'colab' : s.compute_target || 'local')
    setColabGpuTier(
      (warmGpuReady && (colabPool?.gpu_tier === 'A100' || colabPool?.gpu_tier === 'H100' || colabPool?.gpu_tier === 'L4')
        ? colabPool.gpu_tier
        : s.colab_gpu_tier) || 'A100',
    )
    setColabVlmModel(s.colab_vlm_model || 'auto')
    setGdriveAutoBackup(s.gdrive_auto_backup ?? true)
    setAsrProvider(s.asr_provider || 'local')
    setVisionVerify(s.vision_verify_mode || 'local')
    setLlmProvider(s.llm_provider || 'deepseek')
    setAnalysisFps(s.analysis_fps || 15)
  }, [s, warmGpuReady, colabPool?.gpu_tier])

  const handleSetCount = (n: number) => {
    const clamped = Math.max(1, Math.min(6, n))
    setSpeakerCount(clamped)
    setAssignments((prev) => {
      const next = { ...prev }
      for (const key of Object.keys(next)) {
        if (next[key] > clamped) next[key] = clamped
      }
      return next
    })
  }

  const handleSubmit = async () => {
    const groups: ConfirmedSpeakerGroup[] = []
    for (let slot = 1; slot <= speakerCount; slot++) {
      const memberIds = candidates
        .filter((c) => assignments[c.id] === slot)
        .map((c) => c.id)
      if (memberIds.length > 0) {
        groups.push({
          display_name: speakerNames[slot - 1]?.trim() || `主讲人 ${slot}`,
          cluster_ids: memberIds,
          lock_spatial_zone: lockSpatialZone,
        })
      }
    }
    if (candidates.length > 0 && groups.length === 0) {
      setErr('请至少保留并分配 1 位主讲人（不要把全部候选人脸都设为“忽略”）')
      return
    }
    setSubmitting(true)
    setErr('')
    try {
      if (mode === 'prepare' && onConfirmPrepare) {
        await onConfirmPrepare({
          confirmed_speakers: groups,
          expected_speaker_count: Math.max(1, groups.length || speakerCount),
          compute_target: computeTarget,
          colab_gpu_tier: colabGpuTier,
          colab_vlm_model: colabVlmModel,
          gdrive_auto_backup: gdriveAutoBackup,
          asr_provider: asrProvider,
          vision_verify_mode: visionVerify,
          llm_provider: llmProvider,
          analysis_fps: analysisFps,
          focus_context: focusContext,
        })
      } else if (mode === 'merge' && onConfirmMerge) {
        await onConfirmMerge(groups, reanalyzeLlm)
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : '提交失败')
    } finally {
      setSubmitting(false)
    }
  }

  const overviewUrl =
    mode === 'prepare' && discovery?.preview_frame
      ? getCropUrl(sessionId, discovery.preview_frame)
      : null

  return (
    <Modal
      title={mode === 'prepare' ? `确认有几个人在讲话：${title}` : `整理人物：${title}`}
      description={
        mode === 'prepare'
          ? '同一个人的侧脸或大笑可能被识别成多组头像。把它们归到同一位主讲人，后续会按你确认的人物追踪和区分声音。'
          : '把重复拆分的同一个人合并到一组，或忽略误检的背景头像。不需要重新跑视频。'
      }
      busy={submitting}
      onClose={onClose}
      footer={
        <>
          {err && <p role="alert" className="mr-auto text-xs text-crit">{err}</p>}
          <button type="button" onClick={onClose} disabled={submitting} className="btn">
            取消
          </button>
          <button type="button" disabled={submitting} onClick={handleSubmit} className="btn btn-primary">
            {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
            {mode === 'prepare' ? `确认 ${speakerCount} 人，开始分析` : `合并为 ${speakerCount} 人`}
          </button>
        </>
      }
    >
      <div className="p-5">
        {/* Step A: Speaker Count + Custom Names */}
        <div>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[13px] font-bold text-ink">主讲人数</span>
              <div className="seg num" role="group" aria-label="主讲人数">
                {Array.from({ length: Math.max(4, speakerCount) }, (_, i) => i + 1).map((n) => (
                  <button key={n} type="button" aria-pressed={speakerCount === n} onClick={() => handleSetCount(n)} className="!min-w-10">
                    {n}
                  </button>
                ))}
                {speakerCount >= 4 && speakerCount < 6 && (
                  <button type="button" onClick={() => handleSetCount(speakerCount + 1)} aria-label="再加一人">
                    <Plus className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>

            {mode === 'prepare' && (
              <label className="flex cursor-pointer items-center gap-1.5 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={lockSpatialZone}
                  onChange={(e) => setLockSpatialZone(e.target.checked)}
                />
                每个人位置固定（连麦、双人采访建议开启）
              </label>
            )}
          </div>

          <div className="mt-3 grid gap-2 sm:grid-cols-2 md:grid-cols-3">
            {Array.from({ length: speakerCount }, (_, i) => i + 1).map((slot) => {
              const countInSlot = candidates.filter((c) => assignments[c.id] === slot).length
              return (
                <div
                  key={slot}
                  className="flex min-h-9 items-center gap-3 rounded-ctl border border-line-2 bg-well px-3 focus-within:border-act"
                >
                  <span className="num text-xs font-bold text-dim">
                    P{slot}
                  </span>
                  <input
                    value={speakerNames[slot - 1]}
                    onChange={(e) => {
                      const next = [...speakerNames]
                      next[slot - 1] = e.target.value
                      setSpeakerNames(next)
                    }}
                    placeholder={`主讲人 ${slot} 的名字`}
                    aria-label={`主讲人 ${slot} 的名字`}
                    className="min-w-0 flex-1 bg-transparent text-xs text-ink outline-none"
                  />
                  <span className="num text-2xs text-dim">
                    {countInSlot} 组
                  </span>
                </div>
              )
            })}
          </div>
        </div>

        {/* Step B: Discovered Face Clusters + Overview Preview */}
        <div className="mt-6 grid gap-5 lg:grid-cols-[260px_1fr]">
          {overviewUrl && (
            <div>
              <div className="mb-1.5 flex items-center justify-between text-2xs text-dim">
                <span>参考画面</span>
                {discovery && (
                  <span className="num">
                    {discovery.width}×{discovery.height}　{formatTime(discovery.duration_sec, false)}
                  </span>
                )}
              </div>
              <img
                src={overviewUrl}
                alt="画面位置参考"
                className="max-h-80 w-full bg-well object-contain"
              />
            </div>
          )}

          <div className={overviewUrl ? '' : 'lg:col-span-2'}>
            <div className="mb-2 text-xs font-bold text-ink">
              每组头像是谁？
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2">
              {candidates.map((c) => {
                const assigned = assignments[c.id] ?? 0
                return (
                  <div
                    key={c.id}
                    className={`rounded-ctl border p-3 transition ${
                      assigned === 0
                        ? 'border-line bg-ground'
                        : 'border-line-2 bg-raised'
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <div className={`flex shrink-0 gap-px ${assigned === 0 ? 'opacity-40 grayscale' : ''}`}>
                        {c.thumbnails.slice(0, 3).map((th, idx) => {
                          const url = getCropUrl(sessionId, th)
                          return url ? (
                            <img
                              key={idx}
                              src={url}
                              alt={c.id}
                              className="h-12 w-12 object-cover"
                            />
                          ) : null
                        })}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-bold text-ink">{c.label}</div>
                        <div className="num text-2xs text-dim">{c.sublabel}</div>
                      </div>
                    </div>

                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {Array.from({ length: speakerCount }, (_, i) => i + 1).map((slot) => (
                        <button
                          key={slot}
                          type="button"
                          aria-pressed={assigned === slot}
                          onClick={() => setAssignments((prev) => ({ ...prev, [c.id]: slot }))}
                          className="btn btn-sm max-w-[16ch]"
                        >
                          <span className="truncate">{speakerNames[slot - 1] || `主讲人 ${slot}`}</span>
                        </button>
                      ))}
                      <button
                        type="button"
                        aria-pressed={assigned === 0}
                        onClick={() => setAssignments((prev) => ({ ...prev, [c.id]: 0 }))}
                        className="btn btn-sm"
                      >
                        <Trash2 className="h-3 w-3" />
                        忽略
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>

        {/* Step C: Compute Target (Colab Pro GPU vs Local Mac) + Stage Engine Selection */}
        {mode === 'prepare' && (
          <div className="mt-6 space-y-4 border-t border-line pt-5">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[13px] font-bold text-ink">在哪里运行</span>
              <div className="seg" role="group" aria-label="运行位置">
                <button type="button" aria-pressed={computeTarget === 'local'} onClick={() => setComputeTarget('local')}>
                  本机与云端 API
                </button>
                <button
                  type="button"
                  aria-pressed={computeTarget === 'colab'}
                  onClick={() => {
                    setComputeTarget('colab')
                    if (analysisFps < 25) setAnalysisFps(25)
                  }}
                >
                  Colab Pro GPU
                </button>
              </div>
              {warmGpuReady ? (
                <span className="rounded-[2px] border border-ok/40 bg-ok/10 px-2 py-0.5 text-xs font-bold text-ok">
                  已抢到 Colab {colabPool?.gpu_tier || 'A100'} 暖机待命（已自动选中 · 启用 41-AU Swin-Base + SMIRK 3D 发烧栈）
                </span>
              ) : (
                computeTarget === 'colab' && <span className="text-xs text-bill">按使用时长计费 · 自动启用 41-AU Swin-Base + SMIRK 3D</span>
              )}
            </div>

            {computeTarget === 'colab' ? (
              <div className="space-y-3">
                <div className="grid gap-3 md:grid-cols-3">
                  <div>
                    <label className="field-label">GPU 规格（不会降级到 T4）</label>
                    <select
                      value={colabGpuTier}
                      onChange={(e) => setColabGpuTier(e.target.value as ColabGPUTier)}
                      className="field w-full"
                    >
                      <option value="A100">A100 (40/80GB) · 推荐（缺货自动转本机 Mac）</option>
                      <option value="H100">H100 (80GB) · 顶级算力（缺货试 A100 → 转本机）</option>
                      <option value="L4">L4 (24GB) · 单条约同 M3 Pro（仅建议多视频批量）</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">云端模型</label>
                    <select
                      value={colabVlmModel}
                      onChange={(e) => setColabVlmModel(e.target.value)}
                      className="field w-full"
                    >
                      <option value="auto">智能按显存选最强（A100→32B / L4→7B BF16）</option>
                      <option value="Qwen/Qwen2.5-VL-32B-Instruct">Qwen2.5-VL-32B-Instruct（32B 旗舰）</option>
                      <option value="Qwen/Qwen2.5-VL-72B-Instruct-AWQ">Qwen2.5-VL-72B-Instruct-AWQ（72B 顶配）</option>
                      <option value="Qwen/Qwen3-VL-8B-Instruct">Qwen3-VL-8B-Instruct（L4 极速）</option>
                      <option value="use_stage3_api">仅 Colab 跑 25-30fps 视觉+语音 → 回传走外部 API</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">采样帧率</label>
                    <select
                      value={analysisFps}
                      onChange={(e) => setAnalysisFps(Number(e.target.value))}
                      className="field w-full"
                    >
                      <option value={15}>15 FPS · 极速省额度</option>
                      <option value={25}>25 FPS · GPU 满血微表情推荐</option>
                      <option value={30}>30 FPS · 原生满帧极限精度</option>
                    </select>
                  </div>
                </div>
                <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                  <input
                    type="checkbox"
                    checked={gdriveAutoBackup}
                    onChange={(e) => setGdriveAutoBackup(e.target.checked)}
                  />
                  跑完备份到 Google 云盘（
                  {s?.colab_keep_alive_mode ?? true
                    ? '显卡保持暖机，用完在顶部释放'
                    : '跑完自动释放显卡'}
                  ）
                </label>
              </div>
            ) : (
            <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="field-label">
                  语音识别与说话人分离
                </label>
                <select
                  value={asrProvider}
                  onChange={(e) => setAsrProvider(e.target.value as ASRProvider)}
                  className="field w-full"
                >
                  {Object.entries(ASR_PROVIDER_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="field-label">
                  视觉与微表情精核
                </label>
                <select
                  value={visionVerify}
                  onChange={(e) => setVisionVerify(e.target.value as VisionVerifyMode)}
                  className="field w-full"
                >
                  {Object.keys(VISION_VERIFY_LABELS).map((k) => (
                    <option key={k} value={k}>
                      {formatVisionVerifyLabel(k, analysisFps)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="field-label">
                  心理与可信度推理
                </label>
                <select
                  value={llmProvider}
                  onChange={(e) => setLlmProvider(e.target.value as LLMProvider)}
                  className="field w-full"
                >
                  {Object.entries(PROVIDER_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="field-label">采样帧率</label>
                <select
                  value={analysisFps}
                  onChange={(e) => setAnalysisFps(Number(e.target.value))}
                  className="field w-full"
                >
                  {![10, 15, 25, 30].includes(analysisFps) && (
                    <option value={analysisFps}>{analysisFps} FPS · 跟随设置页默认帧率</option>
                  )}
                  <option value={10}>10 FPS · 极速推荐（3× 提速，日常对话完全够用）</option>
                  <option value={15}>15 FPS · 均衡推荐（2× 提速，兼顾短微表情）</option>
                  <option value={25}>25 FPS · 微表情高精度（短片特写）</option>
                  <option value={30}>30 FPS · 原生满帧（最慢，仅短片段推荐）</option>
                </select>
              </div>
            </div>
            )}

            <input
              value={focusContext}
              onChange={(e) => setFocusContext(e.target.value)}
              placeholder="背景（可选）：例如双人直播连麦，左女右男，重点看双方的真实情绪"
              className="field w-full"
            />
          </div>
        )}

        {mode === 'merge' && (
          <label className="mt-4 flex cursor-pointer items-center gap-2 text-xs text-ink-2">
            <input
              type="checkbox"
              checked={reanalyzeLlm}
              onChange={(e) => setReanalyzeLlm(e.target.checked)}
            />
            合并后重新生成心理报告（推荐，只需几秒）
          </label>
        )}

      </div>
    </Modal>
  )
}
