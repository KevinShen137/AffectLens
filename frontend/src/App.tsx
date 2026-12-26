import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AudioLines, CloudUpload, Plus, RotateCcw, Settings, Share2, Users, X } from 'lucide-react'
import {
  backupSessionToGdrive,
  cancelSession,
  deleteSession,
  fetchColabPool,
  fetchSettings,
  getSessionDiscovery,
  getSessionResult,
  getVideoUrl,
  listSessions,
  mergeSessionSpeakers,
  prepareVideoSession,
  reanalyzeSessionLLM,
  rediarizeSessionSpeakers,
  releaseColabGpu,
  retrySession,
  sendColabClientLeaveBeacon,
  sendColabClientPing,
  setColabReleaseAfterQueue,
  startConfirmedSession,
  stopColabHunter,
  subscribeSessionProgress,
  updateUtteranceSpeaker,
} from './api/client'
import type {
  ASRProvider,
  ColabGPUTier,
  ColabPoolSnapshot,
  ComputeTarget,
  ConfirmedSpeakerGroup,
  LLMProvider,
  SessionAnalysisResult,
  SessionMetadata,
  SettingsResponse,
  SpeakerDiscoveryResult,
  VisionVerifyMode,
} from './types/analysis'
import { ColabGpuBanner } from './components/ColabGpuBanner'
import { VideoUploadDropzone } from './components/VideoUploadDropzone'
import { VideoCanvasPlayer } from './components/VideoCanvasPlayer'
import { SpeakerSelector } from './components/SpeakerSelector'
import { MultiTrackTimeline } from './components/MultiTrackTimeline'
import { ExecutiveReportTab } from './components/ExecutiveReportTab'
import { UtteranceBreakdownTab } from './components/UtteranceBreakdownTab'
import { MindStreamColumn } from './components/MindStreamColumn'
import { MicroExpressionTab } from './components/MicroExpressionTab'
import { LiveWebcamStudio } from './components/LiveWebcamStudio'
import { SessionLibrary } from './components/SessionLibrary'
import { SettingsModal } from './components/SettingsModal'
import { ShareHtmlModal } from './components/ShareHtmlModal'
import { SpeakerConfirmModal } from './components/SpeakerConfirmModal'
import { VIDEO_CHROME_H, StudioWindow, videoWindowHeight, type WindowRect } from './components/StudioWindow'

type TopMode = 'studio' | 'live' | 'history'
type WorkspaceLayoutMode = 'docked' | 'free'
type WindowKey = 'video' | 'utterances' | 'mindstream' | 'micro' | 'timeline' | 'report'

function computeDefaultWindows(
  videoW: number,
  videoH: number,
  personCount: number,
): Record<WindowKey, WindowRect> {
  const vw = Math.max(1200, Math.min(1800, typeof window !== 'undefined' ? window.innerWidth - 48 : 1440))
  const aspect = videoW > 0 && videoH > 0 ? videoW / videoH : 16 / 9
  const isPortrait = aspect < 0.9

  const vidW = Math.max(
    260,
    Math.min(isPortrait ? 380 : 620, vw - (personCount >= 2 ? 860 : 670), Math.round(((isPortrait ? 600 : 410) - VIDEO_CHROME_H) * aspect)),
  )
  const vidH = videoWindowHeight(vidW, aspect)
  const sideTotal = Math.max(580, vw - vidW - 40)
  const leftW = Math.max(personCount >= 2 ? 420 : 320, Math.round(sideTotal * 0.52))
  const rightW = Math.max(personCount >= 2 ? 400 : 310, sideTotal - leftW)
  const vidX = leftW + 16
  const rightX = vidX + vidW + 16
  const topRowH = Math.max(vidH, 600)

  return {
    utterances: { x: 8, y: 8, w: leftW, h: topRowH, z: 2 },
    mindstream: { x: Math.min(vw - 340, 28), y: topRowH + 22, w: Math.min(440, leftW), h: 310, z: 3 },
    video: { x: vidX, y: 8, w: vidW, h: vidH, z: 4 },
    micro: { x: rightX, y: 8, w: rightW, h: topRowH, z: 3 },
    timeline: { x: 8, y: topRowH + 346, w: Math.min(vw - 16, leftW + vidW + rightW + 32), h: 310, z: 1 },
    report: { x: 8, y: topRowH + 670, w: Math.min(vw - 16, leftW + vidW + rightW + 32), h: 480, z: 1 },
  }
}

export default function App() {
  const [mode, setMode] = useState<TopMode>('studio')
  const [layoutMode, setLayoutMode] = useState<WorkspaceLayoutMode>('docked')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [settingsData, setSettingsData] = useState<SettingsResponse | null>(null)
  const [sessions, setSessions] = useState<SessionMetadata[]>([])
  const [activeJob, setActiveJob] = useState<SessionMetadata | null>(null)
  const [currentSession, setCurrentSession] = useState<SessionAnalysisResult | null>(null)
  const [pendingDiscovery, setPendingDiscovery] = useState<SpeakerDiscoveryResult | null>(null)
  const [mergeModalOpen, setMergeModalOpen] = useState(false)
  const [selectedPersonId, setSelectedPersonId] = useState<string | 'auto'>('auto')
  const [currentTime, setCurrentTime] = useState(0)
  const [seekRequest, setSeekRequest] = useState<{ t: number; seq: number } | null>(null)
  const [bannerError, setBannerError] = useState('')
  const [bannerInfo, setBannerInfo] = useState('')
  const [backingUpDrive, setBackingUpDrive] = useState(false)
  const [rediarizing, setRediarizing] = useState(false)
  const [shareHtmlOpen, setShareHtmlOpen] = useState(false)
  const [colabPool, setColabPool] = useState<ColabPoolSnapshot | null>(null)
  const [showQueueUploader, setShowQueueUploader] = useState(false)
  const [liveRunning, setLiveRunning] = useState(false)
  const [liveHasRecording, setLiveHasRecording] = useState(false)
  const [videoAspect, setVideoAspect] = useState<number>(16 / 9)
  const [windows, setWindows] = useState<Record<WindowKey, WindowRect>>(() =>
    computeDefaultWindows(16, 9, 1),
  )
  const topZRef = useRef(10)
  const unsubRef = useRef<(() => void) | null>(null)
  const tabIdRef = useRef<string>(
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `tab_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`,
  )
  const lastUserInputRef = useRef<number>(Date.now())

  const refreshColabPool = useCallback(async () => {
    try {
      const snap = await fetchColabPool()
      setColabPool(snap)
      return snap
    } catch {
      return null
    }
  }, [])

  const opening = useRef(0)
  const view = useRef({ mode, currentSession })
  view.current = { mode, currentSession }

  const openSession = useCallback(async (sessionId: string, background = false) => {
    const request = ++opening.current
    setBannerError('')
    try {
      const data = await getSessionResult(sessionId)
      if (opening.current !== request) return
      if (background && (view.current.mode !== 'studio' || view.current.currentSession)) {
        setBannerInfo('后台视频已完成，请在历史会话中打开结果。')
        return
      }
      setCurrentSession(data)
      setSelectedPersonId(data.persons.length > 1 ? 'auto' : data.persons[0]?.person_id || 'auto')
      setCurrentTime(0)
      setSeekRequest({ t: 0, seq: Date.now() })
      const aspect = data.width > 0 && data.height > 0 ? data.width / data.height : 16 / 9
      setVideoAspect(aspect)
      const initial = computeDefaultWindows(data.width, data.height, data.persons.length)
      try {
        const saved = JSON.parse(localStorage.getItem('affectlens.windows.' + sessionId) || '{}')
        for (const key of Object.keys(initial) as WindowKey[]) {
          const r = saved?.[key]
          if (!r || r.maximized || ![r.x, r.y, r.w, r.h, r.z].every(Number.isFinite)) continue
          if (r.w < 160 || r.h < 120 || r.w > 4000 || r.h > 4000) continue
          initial[key] = {
            ...r, x: Math.max(0, Math.min(r.x, window.innerWidth - 176)),
            y: Math.max(0, Math.min(r.y, 4000)),
          }
          topZRef.current = Math.max(topZRef.current, r.z)
        }
      } catch { /* Private browsing may restrict storage. */ }
      initial.video.h = videoWindowHeight(initial.video.w, aspect)
      setWindows(initial)
      setMode('studio')
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : '加载会话失败')
    }
  }, [])

  const refreshSessions = useCallback(async () => {
    try {
      const list = await listSessions()
      setSessions(list)
      return list
    } catch {
      return []
    }
  }, [])

  const attachJobStream = useCallback(
    (meta: SessionMetadata) => {
      opening.current++
      setCurrentSession(null)
      setActiveJob(meta)
      setMode('studio')
      unsubRef.current?.()
      unsubRef.current = subscribeSessionProgress(
        meta.session_id,
        (updated) => {
          setBannerInfo(prev => prev.startsWith('进度连接中断') ? '' : prev)
          setActiveJob(updated)
          if (updated.status === 'completed') {
            void refreshColabPool()
            refreshSessions().then((list) => {
              const nextQueued = list.find(
                (s) =>
                  s.session_id !== updated.session_id &&
                  (s.status === 'processing' || s.status === 'queued'),
              )
              if (nextQueued) {
                setBannerInfo(
                  `「${updated.title}」已完成并保存。正在切换到队列中的下一个：「${nextQueued.title}」`,
                )
                attachJobStream(nextQueued)
              } else {
                setActiveJob(null)
                if (view.current.mode === 'studio' && !view.current.currentSession) {
                  void openSession(updated.session_id, true)
                } else {
                  setBannerInfo(`「${updated.title}」已完成，请在历史会话中打开结果。`)
                }
              }
            })
          } else if (updated.status === 'failed' || updated.status === 'interrupted') {
            refreshSessions()
            void refreshColabPool()
          } else if (updated.status === 'cancelled') {
            setActiveJob(null)
            refreshSessions()
            void refreshColabPool()
          }
        },
        () => {
          setBannerInfo('进度连接中断，正在自动重连并核对任务状态…')
        },
      )
    },
    [openSession, refreshSessions, refreshColabPool],
  )

  // Poll lightweight Colab warm GPU pool & queue status every 3s for the top persistent banner
  useEffect(() => {
    void refreshColabPool()
    const timer = window.setInterval(() => {
      void refreshColabPool()
    }, 3000)
    return () => window.clearInterval(timer)
  }, [refreshColabPool])

  // Browser presence & 30-min inactivity heartbeat + tab-close beacon safety watchdog
  useEffect(() => {
    const cid = tabIdRef.current
    let lastTouchWrite = 0
    const markActive = () => {
      const now = Date.now()
      if (now - lastTouchWrite >= 4000) {
        lastUserInputRef.current = now
        lastTouchWrite = now
      }
    }
    const events: (keyof WindowEventMap)[] = [
      'pointerdown',
      'keydown',
      'wheel',
      'mousemove',
      'touchstart',
    ]
    events.forEach((ev) => window.addEventListener(ev, markActive, { passive: true }))
    void sendColabClientPing(cid, true)

    const hb = window.setInterval(() => {
      const recentlyActive = Date.now() - lastUserInputRef.current < 25_000
      void sendColabClientPing(cid, recentlyActive)
    }, 15_000)

    let leftSent = false
    const onLeave = () => {
      if (leftSent) return
      leftSent = true
      sendColabClientLeaveBeacon(cid)
    }
    window.addEventListener('pagehide', onLeave)
    window.addEventListener('beforeunload', onLeave)
    return () => {
      window.clearInterval(hb)
      events.forEach((ev) => window.removeEventListener(ev, markActive))
      window.removeEventListener('pagehide', onLeave)
      window.removeEventListener('beforeunload', onLeave)
      onLeave()
    }
  }, [])

  useEffect(() => {
    fetchSettings()
      .then(setSettingsData)
      .catch(() => {})
    let disposed = false
    refreshSessions().then((list) => {
      if (disposed) return
      const requested = new URLSearchParams(window.location.search).get('session')
      if (requested && list.some(s => s.session_id === requested && s.status === 'completed')) {
        void openSession(requested)
        return
      }
      const running = list.find((s) => s.status === 'processing' || s.status === 'queued')
      if (running) attachJobStream(running)
    })
    return () => {
      disposed = true
      unsubRef.current?.()
    }
  }, [refreshSessions, attachJobStream, openSession])

  const handlePrepareUpload = async (params: {
    file: File
    title: string
    onUploadProgress: (info: { loaded: number; total: number; pct: number }) => void
    registerAbort: (abort: () => void) => void
  }) => {
    setBannerError('')
    const { promise, abort } = prepareVideoSession({
      file: params.file,
      title: params.title,
      onUploadProgress: params.onUploadProgress,
    })
    params.registerAbort(abort)
    const discovery = await promise
    refreshSessions()
    setPendingDiscovery(discovery)
  }

  const handleResumeConfirmation = async (sessionId: string) => {
    setBannerError('')
    try {
      const discovery = await getSessionDiscovery(sessionId)
      setPendingDiscovery(discovery)
      setMode('studio')
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : '加载人物预检数据失败')
    }
  }

  const handleConfirmPrepare = async (payload: {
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
  }) => {
    if (!pendingDiscovery) return
    const meta = await startConfirmedSession(pendingDiscovery.session_id, payload)
    setPendingDiscovery(null)
    setShowQueueUploader(false)
    refreshSessions()
    const snap = await refreshColabPool()
    const alreadyWatchingRunningJob =
      activeJob != null &&
      (activeJob.status === 'processing' || activeJob.status === 'queued') &&
      activeJob.session_id !== meta.session_id
    if (alreadyWatchingRunningJob) {
      const qLen = snap?.queue.length || 2
      setBannerInfo(
        `「${meta.title}」已加入排队队列（当前共 ${qLen} 个任务），前序任务完成后将自动开始。`,
      )
      setMode('studio')
    } else {
      attachJobStream(meta)
    }
  }

  const handleReleaseColabGpu = async (force: boolean) => {
    setBannerError('')
    try {
      const res = await releaseColabGpu(force)
      if (res.busy && !force) {
        setBannerError(res.message)
      } else if (res.ok) {
        setBannerInfo(res.message)
      } else {
        setBannerError(res.message)
      }
      await refreshColabPool()
      refreshSessions()
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : '释放云端显卡失败')
    }
  }

  const handleToggleReleaseAfterQueue = async (enabled: boolean) => {
    try {
      const snap = await setColabReleaseAfterQueue(enabled)
      setColabPool(snap)
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : '更新自动释放选项失败')
    }
  }

  const handleUploadNextVideo = () => {
    setMode('studio')
    if (currentSession) {
      setCurrentSession(null)
    }
    if (activeJob && (activeJob.status === 'processing' || activeJob.status === 'queued')) {
      setShowQueueUploader(true)
    }
  }

  const handleManualDriveBackup = async () => {
    if (!currentSession) return
    setBackingUpDrive(true)
    setBannerError('')
    setBannerInfo('')
    try {
      const res = await backupSessionToGdrive(currentSession.session_id)
      setBannerInfo(`已成功备份报告与微表情证据到 Google 云盘：${res.path}`)
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : '云盘备份失败')
    } finally {
      setBackingUpDrive(false)
    }
  }

  const handleConfirmMerge = async (groups: ConfirmedSpeakerGroup[], reanalyzeLlm: boolean) => {
    if (!currentSession) return
    const updated = await mergeSessionSpeakers(currentSession.session_id, groups, reanalyzeLlm)
    setCurrentSession(updated)
    setSelectedPersonId(updated.persons.length > 1 ? 'auto' : updated.persons[0]?.person_id || 'auto')
    setMergeModalOpen(false)
    refreshSessions()
  }

  const handleFixSpeaker = useCallback(async (uttId: string, newSpeakerId: string) => {
    if (!currentSession) return
    try {
      const updated = await updateUtteranceSpeaker(currentSession.session_id, uttId, newSpeakerId)
      setCurrentSession(prev => prev?.session_id === updated.session_id ? updated : prev)
      setBannerInfo('说话人、发言时间及对应实时读心流归属已同步更新。')
      refreshSessions()
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : '修改说话人失败')
    }
  }, [currentSession, refreshSessions])

  const handleRediarizeSpeakers = useCallback(async () => {
    if (!currentSession || rediarizing) return
    setRediarizing(true)
    setBannerError('')
    try {
      const updated = await rediarizeSessionSpeakers(currentSession.session_id, false)
      setCurrentSession(prev => prev?.session_id === updated.session_id ? updated : prev)
      const changed = Number(updated.processing_stats?.voiceprint_changed_utterances || 0)
      setBannerInfo(
        changed > 0
          ? `CAM++ 全局声纹重校完成：已自动修正 ${changed} 句跨分片串人并同步读心流归属；点下方报告区「重新推理」可按新归属重写读心正文。`
          : 'CAM++ 全局声纹核验完成：全部发言人与声纹簇已保持一致。',
      )
      refreshSessions()
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : '声纹重校失败')
    } finally {
      setRediarizing(false)
    }
  }, [currentSession, rediarizing, refreshSessions])

  const handleCancelJob = async (sessionId: string, cleanupFiles: boolean) => {
    try {
      await cancelSession(sessionId, cleanupFiles)
      refreshSessions()
      void refreshColabPool()
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : '中止任务失败')
    }
  }

  const handleRetrySession = async (sessionId: string) => {
    setBannerError('')
    try {
      const meta = await retrySession(sessionId)
      refreshSessions()
      if (meta.status === 'awaiting_confirmation') {
        await handleResumeConfirmation(sessionId)
        return
      }
      attachJobStream(meta)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : '重试分析失败')
    }
  }

  const handleReanalyze = async (
    provider: LLMProvider,
    focusContext: string,
    promptProfileId?: string,
  ) => {
    if (!currentSession) return
    const updated = await reanalyzeSessionLLM(
      currentSession.session_id,
      provider,
      focusContext,
      promptProfileId,
    )
    setCurrentSession(updated)
    refreshSessions()
  }

  const handleDeleteSession = async (sessionId: string) => {
    if (!window.confirm('删除此会话的原视频、报告和切片？此操作不可撤销。')) return
    await deleteSession(sessionId)
    if (currentSession?.session_id === sessionId) setCurrentSession(null)
    if (pendingDiscovery?.session_id === sessionId) setPendingDiscovery(null)
    if (activeJob?.session_id === sessionId) {
      unsubRef.current?.()
      setActiveJob(null)
    }
    refreshSessions()
  }

  const handleSeek = useCallback((t: number) => {
    setCurrentTime(t)
    setSeekRequest({ t, seq: Date.now() })
  }, [])

  const focusWindow = useCallback((key: WindowKey) => {
    topZRef.current += 1
    const nextZ = topZRef.current
    setWindows((prev) => ({
      ...prev,
      [key]: { ...prev[key], z: nextZ },
    }))
  }, [])

  const updateWindow = useCallback((key: WindowKey, next: WindowRect) => {
    setWindows((prev) => ({ ...prev, [key]: { ...next, z: Math.max(prev[key].z, next.z) } }))
  }, [])

  useEffect(() => {
    if (!currentSession || layoutMode !== 'free' || Object.values(windows).some(w => w.maximized)) return
    const timer = window.setTimeout(() => {
      try {
        localStorage.setItem('affectlens.windows.' + currentSession.session_id, JSON.stringify(windows))
      } catch { /* Layout persistence is optional. */ }
    }, 200)
    return () => window.clearTimeout(timer)
  }, [windows, currentSession?.session_id, layoutMode])

  // Keep the video window on the exact source ratio once the real dimensions are known.
  useEffect(() => {
    setWindows((prev) => {
      const h = videoWindowHeight(prev.video.w, videoAspect)
      if (prev.video.maximized || prev.video.h === h) return prev
      return { ...prev, video: { ...prev.video, h } }
    })
  }, [videoAspect])

  // The header and billing strip share one sticky block whose height varies with GPU state.
  const chromeRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = chromeRef.current
    if (!el) return
    const observer = new ResizeObserver(() => {
      document.documentElement.style.setProperty('--chrome-h', `${el.offsetHeight}px`)
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const resetFreeWindows = () => {
    if (!currentSession) return
    setWindows(
      computeDefaultWindows(
        currentSession.width,
        currentSession.height,
        currentSession.persons.length,
      ),
    )
  }

  const resolvedPerson = useMemo(() => {
    if (!currentSession || currentSession.persons.length === 0) return null
    if (selectedPersonId !== 'auto') {
      return (
        currentSession.persons.find((p) => p.person_id === selectedPersonId) ||
        currentSession.persons[0]
      )
    }
    const activeUtt = currentSession.utterances.find(
      (u) => currentTime >= u.start_t && currentTime <= u.end_t,
    )
    if (activeUtt) {
      const found = currentSession.persons.find((p) => p.person_id === activeUtt.speaker_id)
      if (found) return found
    }
    return currentSession.persons[0]
  }, [currentSession, selectedPersonId, currentTime])

  const defaultProvider: LLMProvider = settingsData?.settings.llm_provider || 'gemini'
  const activeModelBadge = useMemo(() => {
    const s = settingsData?.settings
    if (!s) return defaultProvider
    if (s.compute_target === 'colab') {
      return `Colab ${s.colab_gpu_tier}`
    }
    const map: Record<string, string> = {
      gemini: `Gemini ${s.gemini_model}`,
      dashscope: `百炼 ${s.dashscope_model}`,
      doubao: `豆包 ${s.doubao_model.slice(0, 18)}`,
      zhipu: `智谱 ${s.zhipu_model}`,
      deepseek: `DeepSeek ${s.deepseek_model}`,
      openai_compatible: `API ${s.openai_model}`,
      ollama: `Ollama ${s.ollama_model}`,
      mlx: 'MLX Qwen2.5-VL-7B',
      heuristic: '本地规则',
    }
    return map[s.llm_provider] || s.llm_provider
  }, [settingsData, defaultProvider])

  const isPortraitVideo =
    currentSession != null && currentSession.height > currentSession.width * 1.05
  const isMultiSpeaker = (currentSession?.persons.length || 0) >= 2

  const freeCanvasHeight = useMemo(() => {
    const maxBottom = Math.max(
      ...Object.values(windows).map((w) => w.y + w.h),
      920,
    )
    return Math.max(1100, maxBottom + 240)
  }, [windows])

  const timeline = currentSession && (
    <MultiTrackTimeline
      person={resolvedPerson}
      utterances={currentSession.utterances}
      microExpressions={currentSession.micro_expressions}
      durationSec={currentSession.duration_sec}
      currentTime={currentTime}
      onSeek={handleSeek}
    />
  )
  const utterancePanel = currentSession && (
    <UtteranceBreakdownTab
      sessionId={currentSession.session_id}
      persons={currentSession.persons}
      utterances={currentSession.utterances}
      monologueStream={currentSession.inner_monologue_stream || []}
      selectedPersonId={selectedPersonId}
      currentTime={currentTime}
      onSeek={handleSeek}
      onFixSpeaker={handleFixSpeaker}
    />
  )
  const mindstreamPanel = currentSession && (
    <MindStreamColumn
      entries={currentSession.inner_monologue_stream || []}
      persons={currentSession.persons}
      selectedPersonId={selectedPersonId}
      currentTime={currentTime}
      showHeader={false}
      onSeek={handleSeek}
    />
  )
  const microPanel = currentSession && (
    <MicroExpressionTab
      sessionId={currentSession.session_id}
      persons={currentSession.persons}
      selectedPersonId={selectedPersonId}
      fallbackPerson={resolvedPerson}
      microExpressions={currentSession.micro_expressions}
      currentTime={currentTime}
      onSeek={handleSeek}
    />
  )
  const report = currentSession && (
    <ExecutiveReportTab
      session={currentSession}
      currentTime={currentTime}
      onSeek={handleSeek}
      onReanalyze={handleReanalyze}
      onOpenShareHtml={() => setShareHtmlOpen(true)}
    />
  )
  const player = (fillWindow: boolean) =>
    currentSession && (
      <VideoCanvasPlayer
        sessionId={currentSession.session_id}
        denseMeshAvailable={Boolean(currentSession.processing_stats?.dense_mesh_available)}
        videoUrl={currentSession.filename ? getVideoUrl(currentSession.session_id) : null}
        videoWidth={currentSession.width}
        videoHeight={currentSession.height}
        durationSec={currentSession.duration_sec}
        overlays={currentSession.frame_overlays}
        currentTime={currentTime}
        seekRequest={seekRequest}
        selectedPersonId={selectedPersonId}
        fillWindow={fillWindow}
        onTimeUpdate={setCurrentTime}
        onAspectKnown={setVideoAspect}
      />
    )

  // Flanks fill the screen below the chrome and session bar, so all evidence is visible at once.
  const flankClass = `flex h-[640px] min-w-0 flex-col overflow-hidden bg-panel xl:sticky xl:top-[var(--chrome-h)] ${
    isPortraitVideo
      ? 'xl:h-0 xl:min-h-full'
      : 'xl:h-[max(520px,calc(100dvh-var(--chrome-h)-66px))]'
  }`

  return (
    <div className="min-h-screen bg-ground text-ink">
      <div ref={chromeRef} className="sticky top-0 z-30 border-b border-line-2 bg-ground">
        <header className="flex min-h-12 flex-wrap items-stretch gap-x-8 px-4">
          <span className="flex items-center text-[15px] font-bold tracking-tight text-ink">AffectLens</span>

          <nav aria-label="工作区" className="flex items-stretch gap-1">
            {[
              { id: 'studio' as TopMode, label: '视频分析' },
              { id: 'live' as TopMode, label: '实时摄像头' },
              { id: 'history' as TopMode, label: '历史会话', count: sessions.length },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                aria-current={mode === item.id ? 'page' : undefined}
                onClick={() => setMode(item.id)}
                className={`relative flex min-h-12 items-center gap-2 px-3 text-[13px] transition-colors ${
                  mode === item.id ? 'font-bold text-ink' : 'text-dim hover:text-ink'
                }`}
              >
                {item.label}
                {item.count ? <span className="num text-2xs font-normal text-mute">{item.count}</span> : null}
                {item.id === 'live' && liveRunning && (
                  <span className="h-2 w-2 animate-pulse rounded-full bg-crit" title="摄像头运行中" />
                )}
                {mode === item.id && <span aria-hidden="true" className="absolute inset-x-3 bottom-0 h-0.5 bg-act" />}
              </button>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-2">
            {mode === 'studio' && currentSession && (
              <button
                type="button"
                onClick={() => {
                  setCurrentSession(null)
                  setActiveJob(null)
                }}
                className="btn btn-sm"
              >
                <Plus className="h-3.5 w-3.5" />
                载入新视频
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                fetchSettings()
                  .then(setSettingsData)
                  .catch(() => {})
                setSettingsOpen(true)
              }}
              className="btn btn-sm btn-quiet"
            >
              <Settings className="h-3.5 w-3.5" />
              引擎设置
              <span className="num max-w-[24ch] truncate text-mute">{activeModelBadge}</span>
            </button>
          </div>
        </header>

        <ColabGpuBanner
          pool={colabPool}
          colabModeSelected={settingsData?.settings.compute_target === 'colab'}
          onRelease={handleReleaseColabGpu}
          onToggleReleaseAfterQueue={handleToggleReleaseAfterQueue}
          onUploadNextVideo={handleUploadNextVideo}
          onStopHunter={async () => {
            await stopColabHunter()
            await refreshColabPool()
          }}
        />
      </div>

      <main>
        {[
          { text: bannerError, clear: () => setBannerError(''), role: 'alert', color: 'text-crit' },
          { text: bannerInfo, clear: () => setBannerInfo(''), role: 'status', color: 'text-ink' },
        ].map(
          (n) =>
            n.text && (
              <div key={n.role} role={n.role} className="flex items-center justify-between gap-4 border-b border-line bg-raised px-4 py-1.5 text-xs">
                <span className={`min-w-0 break-words ${n.color}`}>{n.text}</span>
                <button type="button" onClick={n.clear} className="btn btn-quiet btn-icon" aria-label="关闭提示">
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ),
        )}

        {mode === 'studio' && !currentSession && (
          <VideoUploadDropzone
            settingsData={settingsData}
            activeJob={activeJob}
            colabPool={colabPool}
            onRefreshColabPool={refreshColabPool}
            onReleaseColabGpu={handleReleaseColabGpu}
            showQueueUploader={showQueueUploader}
            onToggleQueueUploader={() => setShowQueueUploader((v) => !v)}
            onPrepare={handlePrepareUpload}
            onCancelJob={handleCancelJob}
            onRetry={handleRetrySession}
            onDismiss={() => setActiveJob(null)}
            onOpenSettings={() => setSettingsOpen(true)}
          />
        )}

        {mode === 'studio' && currentSession && (
          <>
            <div className="flex min-h-[65px] flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-line px-4 py-2">
              <div className="min-w-0 flex-1 basis-60">
                <h1 className="truncate text-[15px] font-bold text-ink" title={currentSession.title}>
                  {currentSession.title}
                </h1>
                <div
                  className="num truncate text-2xs text-dim"
                  title={`语言 ${currentSession.language}，分析耗时 ${String(currentSession.processing_stats?.elapsed_sec ?? '-')} 秒`}
                >
                  {currentSession.width}×{currentSession.height}，原片 {currentSession.fps} fps，按 {currentSession.analysis_fps} fps 分析
                </div>
              </div>

              <SpeakerSelector
                sessionId={currentSession.session_id}
                persons={currentSession.persons}
                selectedPersonId={selectedPersonId}
                onSelect={setSelectedPersonId}
              />

              <div className="flex flex-wrap items-center gap-2">
                {currentSession.persons.length > 1 && (
                  <>
                    <button
                      type="button"
                      disabled={rediarizing}
                      onClick={handleRediarizeSpeakers}
                      className="btn btn-sm"
                      title="用 FunASR CAM++ 全局声纹 + 唇动重新统一对齐跨分片说话人，免重跑视频"
                    >
                      <AudioLines className="h-3.5 w-3.5" />
                      {rediarizing ? '声纹重校中…' : '声纹重校'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setMergeModalOpen(true)}
                      className="btn btn-sm"
                      title="合并被拆成多份的同一个人，删除误检头像，修改姓名"
                    >
                      <Users className="h-3.5 w-3.5" />
                      整理人物
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setShareHtmlOpen(true)}
                  className="btn btn-sm btn-primary"
                  title="导出单个离线交互式 HTML 录屏回放文件，发给别人双击浏览器即可同步观看"
                >
                  <Share2 className="h-3.5 w-3.5" />
                  导出回放 HTML
                </button>
                <button
                  type="button"
                  disabled={backingUpDrive}
                  onClick={handleManualDriveBackup}
                  className="btn btn-sm"
                  title="把报告、JSON 和微表情切片备份到 Google 云盘"
                >
                  <CloudUpload className="h-3.5 w-3.5" />
                  {backingUpDrive ? '正在备份…' : '存云盘'}
                </button>
                <div className="seg" role="group" aria-label="布局">
                  <button type="button" aria-pressed={layoutMode === 'docked'} onClick={() => setLayoutMode('docked')}>
                    分栏
                  </button>
                  <button type="button" aria-pressed={layoutMode === 'free'} onClick={() => setLayoutMode('free')}>
                    自由窗口
                  </button>
                </div>
                {layoutMode === 'free' && (
                  <button type="button" onClick={resetFreeWindows} className="btn btn-sm btn-quiet">
                    <RotateCcw className="h-3.5 w-3.5" />
                    重置布局
                  </button>
                )}
              </div>
            </div>

            {layoutMode === 'docked' && (
              <div className="space-y-px bg-line">
                <div
                  className={`grid items-start gap-px ${
                    isPortraitVideo
                      ? 'xl:grid-cols-[minmax(424px,1fr)_minmax(420px,480px)_minmax(404px,1fr)]'
                      : isMultiSpeaker
                        ? `xl:grid-cols-[minmax(424px,1fr)_minmax(420px,1.8fr)_minmax(404px,1fr)] ${
                            currentSession.persons.length >= 3
                              ? 'min-[112.5rem]:grid-cols-[626px_minmax(0,1fr)_596px]'
                              : ''
                          }`
                        : 'xl:grid-cols-[340px_minmax(0,1fr)_320px] 2xl:grid-cols-[400px_minmax(0,1fr)_380px]'
                  }`}
                >
                  <div className={`order-2 xl:order-1 ${flankClass}`}>{utterancePanel}</div>

                  <div
                    className={`order-1 flex min-w-0 flex-col gap-px self-stretch xl:order-2 ${
                      isPortraitVideo ? 'bg-panel' : 'bg-line'
                    }`}
                  >
                    {player(false)}
                    {!isPortraitVideo && <div className="min-h-0 flex-1">{timeline}</div>}
                  </div>

                  <div className={`order-3 ${flankClass}`}>{microPanel}</div>
                </div>

                {isPortraitVideo && timeline}
                {report}
              </div>
            )}

            {layoutMode === 'free' && (
              <div
                className="relative isolate w-full overflow-x-auto bg-well"
                style={{ minHeight: `${freeCanvasHeight}px` }}
              >
                <StudioWindow
                  title="视频"
                  subtitle={`${currentSession.width}×${currentSession.height}`}
                  rect={windows.video}
                  aspectRatio={videoAspect}
                  minW={220}
                  minH={260}
                  onFocus={() => focusWindow('video')}
                  onChange={(r) => updateWindow('video', r)}
                >
                  {player(true)}
                </StudioWindow>

                <StudioWindow
                  title="逐句言行"
                  rect={windows.utterances}
                  minW={300}
                  minH={300}
                  onFocus={() => focusWindow('utterances')}
                  onChange={(r) => updateWindow('utterances', r)}
                >
                  {utterancePanel}
                </StudioWindow>

                <StudioWindow
                  title="实时读心流"
                  subtitle={`${(currentSession.inner_monologue_stream || []).length} 条`}
                  rect={windows.mindstream}
                  minW={280}
                  minH={240}
                  onFocus={() => focusWindow('mindstream')}
                  onChange={(r) => updateWindow('mindstream', r)}
                >
                  {mindstreamPanel}
                </StudioWindow>

                <StudioWindow
                  title="微表情与 AU"
                  rect={windows.micro}
                  minW={300}
                  minH={300}
                  onFocus={() => focusWindow('micro')}
                  onChange={(r) => updateWindow('micro', r)}
                >
                  {microPanel}
                </StudioWindow>

                <StudioWindow
                  title="时间轴"
                  rect={windows.timeline}
                  minW={480}
                  minH={240}
                  onFocus={() => focusWindow('timeline')}
                  onChange={(r) => updateWindow('timeline', r)}
                >
                  {timeline}
                </StudioWindow>

                <StudioWindow
                  title="心理洞察报告"
                  rect={windows.report}
                  minW={480}
                  minH={280}
                  onFocus={() => focusWindow('report')}
                  onChange={(r) => updateWindow('report', r)}
                >
                  {report}
                </StudioWindow>
              </div>
            )}
          </>
        )}

        {(mode === 'live' || liveRunning || liveHasRecording) && (
          <div className={mode === 'live' ? 'px-4 py-4' : 'hidden'}>
            <LiveWebcamStudio
              settingsData={settingsData}
              activeVideoJob={activeJob}
              onSettingsUpdated={setSettingsData}
              onLiveRunningChange={setLiveRunning}
              onRecordingChange={setLiveHasRecording}
              onSessionSaved={(sid) => {
                refreshSessions()
                openSession(sid)
              }}
            />
          </div>
        )}

        {mode === 'history' && (
          <SessionLibrary
            sessions={sessions}
            onOpen={openSession}
            onAttachJob={attachJobStream}
            onResumeConfirmation={handleResumeConfirmation}
            onRetry={handleRetrySession}
            onDelete={handleDeleteSession}
          />
        )}
      </main>

      {/* Pre-Analysis Human-in-the-Loop Speaker Confirmation Modal */}
      {pendingDiscovery && (
        <SpeakerConfirmModal
          mode="prepare"
          sessionId={pendingDiscovery.session_id}
          title={pendingDiscovery.title}
          discovery={pendingDiscovery}
          settingsData={settingsData}
          colabPool={colabPool}
          onClose={() => setPendingDiscovery(null)}
          onConfirmPrepare={handleConfirmPrepare}
        />
      )}

      {/* Post-Hoc Instant Speaker Merge Modal for Existing Analyzed Sessions */}
      {mergeModalOpen && currentSession && (
        <SpeakerConfirmModal
          mode="merge"
          sessionId={currentSession.session_id}
          title={currentSession.title}
          existingPersons={currentSession.persons}
          settingsData={settingsData}
          onClose={() => setMergeModalOpen(false)}
          onConfirmMerge={handleConfirmMerge}
        />
      )}

      <SettingsModal
        open={settingsOpen}
        settingsData={settingsData}
        onClose={() => setSettingsOpen(false)}
        onUpdated={(data) => setSettingsData(data)}
      />

      <ShareHtmlModal
        open={shareHtmlOpen}
        session={currentSession}
        onClose={() => setShareHtmlOpen(false)}
      />
    </div>
  )
}
