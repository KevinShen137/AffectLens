import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Camera,
  CameraOff,
  Circle,
  Download,
  Loader2,
  Mic,
  MicOff,
  RotateCcw,
  Save,
  ShieldAlert,
  Sparkles,
  Square,
} from 'lucide-react'
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from 'recharts'
import type {
  ASRProvider,
  DeepReport,
  FrameFaceOverlay,
  LLMProvider,
  MicroExpressionEvent,
  SessionMetadata,
  SettingsResponse,
  UtteranceAnalysis,
} from '../types/analysis'
import { attachSessionRecording, saveSettings } from '../api/client'
import {
  EMOTION_META,
  PROVIDER_LABELS,
  congruenceBadge,
  duchenneBadge,
  formatTime,
} from '../utils/format'
import { HUD_FONT, PALETTE, strokeReticle } from '../utils/palette'

interface Props {
  settingsData: SettingsResponse | null
  activeVideoJob: SessionMetadata | null
  onSettingsUpdated: (data: SettingsResponse) => void
  onRecordingChange?: (retained: boolean) => void
  onLiveRunningChange?: (running: boolean) => void
  onSessionSaved: (sessionId: string) => void
}

interface LiveChartPoint {
  t: number
  stress: number
  cogLoad: number
  valencePct: number
}

function downsampleTo16k(buffer: Float32Array, inputRate: number): Float32Array {
  if (inputRate === 16000) return buffer
  const ratio = inputRate / 16000
  const newLen = Math.floor(buffer.length / ratio)
  const out = new Float32Array(newLen)
  for (let i = 0; i < newLen; i++) {
    out[i] = buffer[Math.floor(i * ratio)]
  }
  return out
}

function float32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength)
  let binary = ''
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk))
  }
  return btoa(binary)
}

function pickRecorderMime(): { mimeType: string; ext: string } {
  if (typeof MediaRecorder === 'undefined') return { mimeType: '', ext: 'webm' }
  const candidates = [
    { mimeType: 'video/mp4;codecs=avc1,mp4a.40.2', ext: 'mp4' },
    { mimeType: 'video/mp4', ext: 'mp4' },
    { mimeType: 'video/webm;codecs=vp9,opus', ext: 'webm' },
    { mimeType: 'video/webm;codecs=vp8,opus', ext: 'webm' },
    { mimeType: 'video/webm', ext: 'webm' },
  ]
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported(c.mimeType)) return c
  }
  return { mimeType: '', ext: 'webm' }
}

export const LiveWebcamStudio: React.FC<Props> = ({
  settingsData,
  activeVideoJob,
  onSettingsUpdated,
  onLiveRunningChange,
  onRecordingChange,
  onSessionSaved,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const captureRef = useRef<HTMLCanvasElement>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const liveAttempt = useRef<symbol | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const timerRef = useRef<number | null>(null)
  const inFlightRef = useRef(false)
  const audioPending = useRef(false)
  const [uploadPct, setUploadPct] = useState<number | null>(null)
  const [pendingArchive, setPendingArchive] = useState<string | null>(null)
  const startTimeRef = useRef(0)

  // MediaRecorder state for webcam video recording
  const recorderRef = useRef<MediaRecorder | null>(null)
  const recChunksRef = useRef<Blob[]>([])
  const recExtRef = useRef<string>('webm')
  const recTimerRef = useRef<number | null>(null)
  const recordedBlobRef = useRef<Blob | null>(null)

  // Decoupled Live Webcam engine settings (completely separate from Video Studio!)
  const s = settingsData?.settings
  const [liveFps, setLiveFps] = useState<number>(s?.live_fps || 10)
  const [liveAsr, setLiveAsr] = useState<ASRProvider>(s?.live_asr_provider || 'local')
  const [liveLlm, setLiveLlm] = useState<LLMProvider>(s?.live_llm_provider || 'heuristic')
  const liveAsrRef = useRef<ASRProvider>(liveAsr)
  const liveFpsRef = useRef<number>(liveFps)

  useEffect(() => {
    liveAsrRef.current = liveAsr
  }, [liveAsr])

  useEffect(() => {
    liveFpsRef.current = liveFps
  }, [liveFps])

  useEffect(() => {
    if (!s) return
    setLiveFps(s.live_fps || 10)
    setLiveAsr(s.live_asr_provider || 'local')
    setLiveLlm(s.live_llm_provider || 'heuristic')
  }, [s?.live_fps, s?.live_asr_provider, s?.live_llm_provider])

  const [running, setRunning] = useState(false)
  const [micEnabled, setMicEnabled] = useState(true)
  const [autoRecordOnStart, setAutoRecordOnStart] = useState(false)
  const [recording, setRecording] = useState(false)
  const [recordSec, setRecordSec] = useState(0)
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null)
  const [wsVideoBusy, setWsVideoBusy] = useState(false)

  const [statusText, setStatusText] = useState('支持多人同框，画面在本机分析')
  const [error, setError] = useState('')
  const [latencyMs, setLatencyMs] = useState(0)
  const [faces, setFaces] = useState<FrameFaceOverlay[]>([])
  const [chartPoints, setChartPoints] = useState<LiveChartPoint[]>([])
  const [blinkBpm, setBlinkBpm] = useState(15)
  const [alerts, setAlerts] = useState<MicroExpressionEvent[]>([])
  const [utterances, setUtterances] = useState<UtteranceAnalysis[]>([])
  const [summaryReport, setSummaryReport] = useState<DeepReport | null>(null)
  const [busySummary, setBusySummary] = useState(false)
  const [busySave, setBusySave] = useState(false)

  const videoStudioBusy =
    wsVideoBusy ||
    Boolean(
      activeVideoJob &&
        (activeVideoJob.status === 'queued' || activeVideoJob.status === 'processing'),
    )

  useEffect(() => {
    onLiveRunningChange?.(running)
  }, [running, onLiveRunningChange])

  useEffect(() => {
    onRecordingChange?.(recording || !!recordedBlob || !!pendingArchive || uploadPct !== null)
  }, [recording, recordedBlob, pendingArchive, uploadPct, onRecordingChange])

  const persistLiveConfig = async (patch: {
    live_fps?: number
    live_asr_provider?: ASRProvider
    live_llm_provider?: LLMProvider
  }) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'set_config', ...patch }))
    }
    try {
      const res = await saveSettings(patch)
      onSettingsUpdated({
        settings: res.settings,
        models_status: settingsData?.models_status || {},
        models_ready: settingsData?.models_ready ?? true,
        local_capabilities: res.local_capabilities ?? settingsData?.local_capabilities,
      })
    } catch {
      // non-fatal
    }
  }

  // Dynamically re-pace frame capture interval whenever liveFps changes while running
  const startFrameLoop = useCallback((fps: number) => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    const intervalMs = Math.max(66, Math.round(1000 / Math.max(3, Math.min(15, fps))))
    timerRef.current = window.setInterval(() => {
      const ws = wsRef.current
      const v = videoRef.current
      const cap = captureRef.current
      if (!ws || !v || !cap || ws.readyState !== WebSocket.OPEN || inFlightRef.current) return
      if (v.videoWidth === 0 || v.videoHeight === 0) return

      const targetW = 640
      const targetH = Math.round((v.videoHeight / v.videoWidth) * targetW)
      if (cap.width !== targetW || cap.height !== targetH) {
        cap.width = targetW
        cap.height = targetH
      }
      const cctx = cap.getContext('2d')
      if (!cctx) return
      cctx.drawImage(v, 0, 0, targetW, targetH)
      const jpegB64 = cap.toDataURL('image/jpeg', 0.72)
      const elapsed = (performance.now() - startTimeRef.current) / 1000
      inFlightRef.current = true
      ws.send(JSON.stringify({ type: 'frame', t: elapsed, image: jpegB64 }))
    }, intervalMs)
  }, [])

  useEffect(() => {
    if (running) {
      startFrameLoop(videoStudioBusy ? Math.min(5, liveFps) : liveFps)
    }
  }, [liveFps, running, startFrameLoop, videoStudioBusy])

  const drawHud = useCallback((currentFaces: FrameFaceOverlay[]) => {
    const canvas = overlayRef.current
    const v = videoRef.current
    if (!canvas || !v) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const rect = canvas.getBoundingClientRect()
    const cw = Math.max(1, Math.round(rect.width))
    const ch = Math.max(1, Math.round(rect.height))
    if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
      canvas.width = cw * dpr
      canvas.height = ch * dpr
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, cw, ch)

    let ox = 0
    let oy = 0
    let rw = cw
    let rh = ch
    if (v.videoWidth > 0 && v.videoHeight > 0) {
      const va = v.videoWidth / v.videoHeight
      const ba = cw / ch
      if (va > ba) {
        rw = cw
        rh = cw / va
        oy = (ch - rh) / 2
      } else {
        rh = ch
        rw = ch * va
        ox = (cw - rw) / 2
      }
    }

    for (const face of currentFaces) {
      const x1 = ox + face.bbox.x1 * rw
      const y1 = oy + face.bbox.y1 * rh
      const x2 = ox + face.bbox.x2 * rw
      const y2 = oy + face.bbox.y2 * rh
      const bw = x2 - x1
      const bh = y2 - y1
      const emo = EMOTION_META[face.dominant_emotion] || EMOTION_META.neutral
      const color = face.is_active_speaker ? PALETTE.now : emo.color

      ctx.strokeStyle = color
      ctx.lineWidth = 2.2
      strokeReticle(ctx, x1, y1, bw, bh)

      ctx.fillStyle = 'rgba(233, 237, 238, 0.85)'
      for (const [lx, ly] of face.landmarks_preview) {
        ctx.beginPath()
        ctx.arc(ox + lx * rw, oy + ly * rh, 1.5, 0, Math.PI * 2)
        ctx.fill()
      }

      if (face.landmarks_preview.length >= 8) {
        const [ix1, iy1] = face.landmarks_preview[6]
        const [ix2, iy2] = face.landmarks_preview[7]
        const gx0 = ox + ((ix1 + ix2) / 2) * rw
        const gy0 = oy + ((iy1 + iy2) / 2) * rh
        const len = Math.max(22, bw * 0.24)
        ctx.strokeStyle = face.gaze.aversion_deg >= 22 ? PALETTE.warn : PALETTE.info
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(gx0, gy0)
        ctx.lineTo(gx0 + face.gaze.x * len, gy0 - face.gaze.y * len)
        ctx.stroke()
      }

      const dBadge = duchenneBadge(face.duchenne_label)
      const label = `${face.person_id}  ${emo.label} ${Math.round(face.emotion_confidence * 100)}%${dBadge ? `  ${dBadge.text}` : ''}`
      ctx.font = `700 11px ${HUD_FONT}`
      const tw = ctx.measureText(label).width + 20
      const ly = Math.max(4, y1 - 23)
      ctx.fillStyle = 'rgba(16, 19, 21, 0.85)'
      ctx.fillRect(x1, ly, tw, 18)
      ctx.fillStyle = emo.color
      ctx.fillRect(x1, ly, 4, 18)
      ctx.fillStyle = PALETTE.ink
      ctx.fillText(label, x1 + 10, ly + 13)
    }
  }, [])

  useEffect(() => {
    drawHud(faces)
  }, [faces, drawHud])

  const stopRecordingAsync = useCallback((): Promise<Blob | null> => {
    return new Promise((resolve) => {
      if (recTimerRef.current) {
        window.clearInterval(recTimerRef.current)
        recTimerRef.current = null
      }
      const mr = recorderRef.current
      if (!mr || mr.state === 'inactive') {
        setRecording(false)
        resolve(recordedBlobRef.current)
        return
      }
      mr.onstop = () => {
        const mime = mr.mimeType || 'video/webm'
        const blob = new Blob(recChunksRef.current, { type: mime })
        recChunksRef.current = []
        recordedBlobRef.current = blob
        setRecordedBlob(blob)
        setRecording(false)
        recorderRef.current = null
        resolve(blob)
      }
      mr.stop()
    })
  }, [])

  const startRecording = useCallback(() => {
    const stream = streamRef.current
    if (!stream || recorderRef.current) return
    if (recordedBlobRef.current && !window.confirm('重新录制会清除上一段录像，确定继续？')) return
    if (typeof MediaRecorder === 'undefined') {
      setError('当前浏览器不支持 MediaRecorder 录像功能')
      return
    }
    const { mimeType, ext } = pickRecorderMime()
    recExtRef.current = ext
    recChunksRef.current = []
    recordedBlobRef.current = null
    setRecordedBlob(null)
    setRecordSec(0)

    try {
      const mr = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2_200_000 })
        : new MediaRecorder(stream)
      let bytes = 0
      mr.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recChunksRef.current.push(ev.data)
          bytes += ev.data.size
          if (bytes >= 512 * 1024 * 1024 && mr.state === 'recording') {
            setError('录像达到 512 MiB，已停止录制。请下载保存或归档。')
            void stopRecordingAsync()
          }
        }
      }
      mr.start(1000)
      recorderRef.current = mr
      setRecording(true)
      const t0 = Date.now()
      recTimerRef.current = window.setInterval(() => {
        setRecordSec(Math.floor((Date.now() - t0) / 1000))
      }, 500)
    } catch (e) {
      setError(e instanceof Error ? `启动录制失败：${e.message}` : '启动录制失败')
    }
  }, [])

  const downloadRecording = () => {
    const blob = recordedBlobRef.current || recordedBlob
    if (!blob) return
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
    a.href = url
    a.download = `AffectLens_live_${ts}.${recExtRef.current}`
    a.click()
    URL.revokeObjectURL(url)
  }

  const stopLive = useCallback(() => {
    liveAttempt.current = null
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      stopRecordingAsync()
    }
    if (timerRef.current) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {})
      audioCtxRef.current = null
    }
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    inFlightRef.current = false
    audioPending.current = false
    setBusySummary(false)
    setBusySave(false)
    setRunning(false)
    setWsVideoBusy(false)
    setStatusText('实时分析已停止')
  }, [stopRecordingAsync])

  useEffect(() => {
    return () => stopLive()
  }, [stopLive])

  const applyAntiConflictMode = () => {
    setLiveFps(5)
    const fastLlm: LLMProvider = s?.deepseek_api_key_set
      ? 'deepseek'
      : s?.gemini_api_key_set
        ? 'gemini'
        : 'heuristic'
    const fastAsr: ASRProvider = s?.dashscope_api_key_set
      ? 'dashscope'
      : s?.gemini_api_key_set
        ? 'gemini'
        : 'local'
    setLiveLlm(fastLlm)
    setLiveAsr(fastAsr)
    persistLiveConfig({ live_fps: 5, live_asr_provider: fastAsr, live_llm_provider: fastLlm })
  }

  const startLive = async () => {
    if (pendingArchive || uploadPct !== null) {
      setError('请先完成录像上传或下载后关闭提示')
      return
    }
    if (liveAttempt.current || recorderRef.current) return
    if (recordedBlobRef.current && !window.confirm('新会话会清除尚未归档的录像，确定继续？')) return
    const attempt = Symbol()
    liveAttempt.current = attempt
    recordedBlobRef.current = null
    setRecordedBlob(null)
    setError('')
    setSummaryReport(null)
    // Auto-throttle to 5 FPS if Video Studio is currently busy in background
    const startFps = videoStudioBusy ? Math.min(liveFpsRef.current, 5) : liveFpsRef.current


    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
        audio: micEnabled,
      })
      if (liveAttempt.current !== attempt) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      if (liveAttempt.current !== attempt) return
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/live`)
      wsRef.current = ws
      startTimeRef.current = performance.now()
      setStatusText('正在连接本地多模态实时分析引擎...')

      ws.onopen = async () => {
        if (wsRef.current !== ws) return
        setRunning(true)
        setStatusText(`实时监控中 · ${startFps} FPS 本地低延迟表情与微表情捕捉`)
        ws.send(
          JSON.stringify({
            type: 'set_config',
            live_asr_provider: liveAsrRef.current,
            live_llm_provider: liveLlm,
          }),
        )
        startFrameLoop(startFps)

        if (autoRecordOnStart) {
          startRecording()
        }

        // Optional live mic streaming (3s chunks downsampled to 16kHz PCM)
        if (micEnabled && stream.getAudioTracks().length > 0) {
          try {
            const audioCtx = new AudioContext()
            audioCtxRef.current = audioCtx
            const src = audioCtx.createMediaStreamSource(stream)
            let chunks: Float32Array[] = []
            let totalSamples = 0
            let chunkStartT = 0
            const chunkThreshold = audioCtx.sampleRate * 3.0

            const acceptSamples = (input: Float32Array) => {
              if (ws !== wsRef.current || ws.readyState !== WebSocket.OPEN) return
              if (totalSamples === 0) {
                chunkStartT = (performance.now() - startTimeRef.current) / 1000
              }
              chunks.push(input)
              totalSamples += input.length
              if (totalSamples >= chunkThreshold) {
                const merged = new Float32Array(totalSamples)
                let offset = 0
                for (const c of chunks) {
                  merged.set(c, offset)
                  offset += c.length
                }
                chunks = []
                totalSamples = 0
                let sumSq = 0
                for (let i = 0; i < merged.length; i++) sumSq += merged[i] * merged[i]
                const rms = Math.sqrt(sumSq / merged.length)
                if (rms >= 0.012 && !audioPending.current && ws.bufferedAmount < 512 * 1024) {
                  audioPending.current = true
                  const down = downsampleTo16k(merged, audioCtx.sampleRate)
                  const tEnd = (performance.now() - startTimeRef.current) / 1000
                  ws.send(
                    JSON.stringify({
                      type: 'audio_chunk',
                      t_start: chunkStartT,
                      t_end: tEnd,
                      sr: 16000,
                      asr_provider: liveAsrRef.current,
                      pcm_f32_b64: float32ToBase64(down),
                    }),
                  )
                }
              }
            }
            if (audioCtx.state === 'suspended') await audioCtx.resume()
            let proc: AudioNode
            try {
              await audioCtx.audioWorklet.addModule('/pcm-capture.js')
              if (ws !== wsRef.current) return
              const node = new AudioWorkletNode(audioCtx, 'affectlens-pcm', {
                channelCount: 1, channelCountMode: 'explicit',
              })
              node.port.onmessage = ev => acceptSamples(ev.data)
              proc = node
            } catch {
              if (ws !== wsRef.current) return
              // Keep older WebKit builds usable without AudioWorklet.
              const legacy = audioCtx.createScriptProcessor(4096, 1, 1)
              legacy.onaudioprocess = ev => acceptSamples(new Float32Array(ev.inputBuffer.getChannelData(0)))
              proc = legacy
            }
            src.connect(proc)
            proc.connect(audioCtx.destination)
          } catch {
            if (ws === wsRef.current) setError('实时音频初始化失败，画面分析仍在运行')
          }
        }
      }

      ws.onmessage = async (ev) => {
        try {
          const msg = JSON.parse(ev.data)
          if (ws !== wsRef.current) return
          if (msg.type === 'ready') {
            setWsVideoBusy(Boolean(msg.video_studio_busy))
          } else if (msg.type === 'audio_ready') {
            audioPending.current = false
          } else if (msg.type === 'frame_result') {
            setWsVideoBusy(Boolean(msg.video_studio_busy))
            inFlightRef.current = false
            setLatencyMs(msg.latency_ms || 0)
            setFaces(msg.faces || [])
            if (msg.primary_metrics) {
              setBlinkBpm(msg.primary_metrics.blink_rate_bpm || 15)
              setChartPoints((prev) => {
                const next = [
                  ...prev,
                  {
                    t: msg.t,
                    stress: msg.primary_metrics.stress_score,
                    cogLoad: msg.primary_metrics.cognitive_load_score,
                    valencePct: Math.round(((msg.primary_metrics.valence + 1) / 2) * 100),
                  },
                ]
                return next.slice(-60)
              })
            }
            if (msg.micro_alerts?.length) {
              setAlerts((prev) => [...msg.micro_alerts, ...prev].slice(0, 20))
            }
          } else if (msg.type === 'transcript_event' && msg.utterance) {
            setUtterances((prev) => [msg.utterance, ...prev].slice(0, 30))
          } else if (msg.type === 'summary_result' && msg.report) {
            setBusySummary(false)
            setSummaryReport(msg.report)
          } else if (msg.type === 'session_saved' && msg.session_id) {
            stopLive()
            await finishArchive(msg.session_id)
          } else if (msg.type === 'error') {
            inFlightRef.current = false
            setError(msg.message || '实时分析出错')
          }
        } catch {
          inFlightRef.current = false
        }
      }

      ws.onerror = () => {
        if (ws !== wsRef.current) return
        setError('WebSocket 连接失败，请确认后端服务已启动')
        stopLive()
      }
      ws.onclose = () => {
        if (ws === wsRef.current) {
          setError('实时连接已断开，摄像头与麦克风已关闭')
          stopLive()
        }
      }
    } catch (err) {
      if (liveAttempt.current !== attempt) return
      setError(
        err instanceof Error
          ? `无法访问摄像头/麦克风：${err.message}`
          : '无法访问摄像头/麦克风，请检查浏览器权限',
      )
      stopLive()
    }
  }

  const triggerSummary = () => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return
    setBusySummary(true)
    wsRef.current.send(JSON.stringify({ type: 'summarize', provider: liveLlm }))
  }

  const finishArchive = async (sid: string) => {
    const blob = recordedBlobRef.current
    if (blob && blob.size > 0) {
      setUploadPct(0)
      try {
        await attachSessionRecording(sid, blob, 'webcam.' + recExtRef.current, setUploadPct)
      } catch {
        setPendingArchive(sid)
        setError('报告已归档，录像上传失败。可重试上传或下载本地录像。')
        return
      } finally {
        setUploadPct(null)
      }
    }
    setPendingArchive(null)
    recordedBlobRef.current = null
    setRecordedBlob(null)
    setError('')
    onSessionSaved(sid)
  }

  const triggerSave = async () => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return
    setBusySave(true)
    // Flush active recording cleanly before archiving so video attaches to the session!
    if (recording) {
      await stopRecordingAsync()
    }
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      setBusySave(false)
      return
    }
    wsRef.current.send(
      JSON.stringify({
        type: 'save_session',
        title: `实时摄像头复盘 ${new Date().toLocaleTimeString('zh-CN', { hour12: false })}`,
        provider: liveLlm,
      }),
    )
  }

  const triggerReset = () => {
    setAlerts([])
    setUtterances([])
    setChartPoints([])
    setSummaryReport(null)
    startTimeRef.current = performance.now()
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'reset' }))
    }
  }

  const primaryFace = faces[0] || null
  const emoMeta = primaryFace
    ? EMOTION_META[primaryFace.dominant_emotion] || EMOTION_META.neutral
    : EMOTION_META.neutral

  return (
    <div className="space-y-4">
      {/* Conflict Guard Warning Banner when Video Studio is running in background */}
      {videoStudioBusy && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-ctl border border-warn/45 bg-warn/10 px-4 py-3 text-xs">
          <div className="flex min-w-0 flex-1 items-start gap-2.5">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
            <div>
              <div className="font-bold text-warn">
                视频分析正在后台运行
                {activeVideoJob ? `（${activeVideoJob.title} · ${Math.round(activeVideoJob.progress)}%）` : ''}
              </div>
              <p className="mt-0.5 text-ink-2">
                两边同时运行可能卡顿。建议摄像头降到 5 FPS，语音和洞察改走云端。
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={applyAntiConflictMode}
            className="btn btn-sm"
          >
            切换到轻量模式
          </button>
        </div>
      )}

      {/* Independent Live Engine Toolbar (Decoupled from Video Studio!) */}
      <div className="grid gap-4 md:grid-cols-3">
        <div>
          <label className="field-label">
            采样帧率
          </label>
          <select
            value={liveFps}
            onChange={(e) => {
              const v = Number(e.target.value)
              setLiveFps(v)
              persistLiveConfig({ live_fps: v })
            }}
            className="field w-full"
          >
            <option value={5}>5 FPS · 省电 / 防冲突模式</option>
            <option value={10}>10 FPS · 实时流畅推荐</option>
            <option value={15}>15 FPS · 高灵敏微表情捕捉</option>
          </select>
        </div>

        <div>
          <label className="field-label">
            语音转写
          </label>
          <select
            value={liveAsr}
            onChange={(e) => {
              const v = e.target.value as ASRProvider
              setLiveAsr(v)
              persistLiveConfig({ live_asr_provider: v })
            }}
            className="field w-full"
          >
            <option value="local">本地 Whisper（免网，约 0.8s）</option>
            <option value="dashscope">阿里云百炼云端（不占本机 CPU）</option>
            <option value="gemini">Google Gemini 云端（不占本机 CPU）</option>
            <option value="openai_compatible">OpenAI 兼容云端（不占本机 CPU）</option>
          </select>
        </div>

        <div>
          <label className="field-label">
            心理洞察
          </label>
          <select
            value={liveLlm}
            onChange={(e) => {
              const v = e.target.value as LLMProvider
              setLiveLlm(v)
              persistLiveConfig({ live_llm_provider: v })
            }}
            className="field w-full"
          >
            {Object.entries(PROVIDER_LABELS).map(([k, lbl]) => (
              <option key={k} value={k}>
                {lbl}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid items-start gap-4 xl:grid-cols-[1.7fr_1fr]">
        {/* Left: Live Camera + HUD + Recording Controls + Rolling Waveforms */}
        <div className="space-y-4">
          <div className="overflow-hidden rounded-ctl border border-line bg-well">
            <div className="relative aspect-video w-full bg-black">
              <video
                ref={videoRef}
                muted
                playsInline
                className="h-full w-full object-contain"
              />
              <canvas
                ref={overlayRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
              <canvas ref={captureRef} className="hidden" />

              {!running && (
                <div className="absolute inset-0 flex flex-col items-start justify-end gap-3 bg-panel p-8">
                  <h1 className="text-2xl font-bold text-ink">对着镜头，实时读取表情与微表情</h1>
                  <p className="max-w-md text-[13px] text-dim">{statusText}</p>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                    <input
                      type="checkbox"
                      checked={autoRecordOnStart}
                      onChange={(e) => setAutoRecordOnStart(e.target.checked)}
                    />
                    开启时同步录像
                  </label>
                  <button
                    type="button"
                    onClick={startLive}
                    className="btn btn-primary mt-1"
                  >
                    <Camera className="h-4 w-4" />
                    开启摄像头
                  </button>
                </div>
              )}

              {running && (
                <div className="num absolute top-3 left-3 flex items-center gap-2 rounded-[2px] bg-well/85 px-2 py-1 text-2xs text-ink">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-ok" />
                  实时 {liveFps} FPS　{faces.length} 人　{latencyMs} ms
                </div>
              )}

              {recording && (
                <div className="num absolute top-3 right-3 flex items-center gap-1.5 rounded-[2px] bg-crit px-2 py-1 text-2xs font-bold text-act-ink">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-act-ink" />
                  录制中 {formatTime(recordSec, false)}
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-panel px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                {running ? (
                  <button
                    type="button"
                    onClick={stopLive}
                    className="btn btn-danger"
                  >
                    <CameraOff className="h-3.5 w-3.5" />
                    停止
                  </button>
                ) : null}

                {/* Live Recording Toggle */}
                {running && (
                  recording ? (
                    <button
                      type="button"
                      onClick={() => stopRecordingAsync()}
                      className="btn btn-danger"
                    >
                      <Square className="h-3 w-3 fill-crit text-crit" />
                      停止录制 ({formatTime(recordSec, false)})
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={startRecording}
                      className="btn btn-danger"
                    >
                      <Circle className="h-3 w-3 fill-crit text-crit" />
                      开启录制
                    </button>
                  )
                )}

                {recordedBlob && !recording && (
                  <button
                    type="button"
                    onClick={downloadRecording}
                    className="btn"
                    title="将刚录制的视频保存到本机下载文件夹"
                  >
                    <Download className="h-3.5 w-3.5" />
                    下载录像 ({(recordedBlob.size / (1024 * 1024)).toFixed(1)} MB)
                  </button>
                )}

                <button
                  type="button"
                  disabled={running}
                  onClick={() => setMicEnabled((v) => !v)}
                  aria-pressed={micEnabled}
                  className="toggle min-h-8 px-2.5 text-xs disabled:opacity-60"
                >
                  {micEnabled ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                  {micEnabled ? '麦克风开' : '麦克风关'}
                </button>

                <button
                  type="button"
                  onClick={triggerReset}
                  className="btn"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  重置基线
                </button>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!running || busySummary}
                  onClick={triggerSummary}
                  className="btn"
                >
                  {busySummary ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                  实时心理洞察
                </button>
                <button
                  type="button"
                  disabled={!running || busySave}
                  onClick={triggerSave}
                  className="btn"
                >
                  {busySave ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                  {recording || recordedBlob ? '归档复盘（含录像）' : '归档复盘'}
                </button>
              </div>
            </div>
          </div>

          {uploadPct !== null && <p role="status" className="text-sm text-ink">录像上传 {uploadPct}%</p>}
          {pendingArchive && uploadPct === null && (
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn btn-sm" onClick={() => finishArchive(pendingArchive)}>重试上传录像</button>
              <button type="button" className="btn btn-sm" onClick={downloadRecording}>下载录像</button>
              <button type="button" className="btn btn-sm" onClick={() => setPendingArchive(null)}>保留报告并关闭提示</button>
            </div>
          )}
          {error && (
            <div className="rounded-ctl border border-crit/40 bg-crit/10 px-4 py-2.5 text-xs text-crit">
              {error}
            </div>
          )}

          {/* Rolling 30s Real-time Stress & Cognitive Load Waveforms */}
          <div className="rounded-ctl border border-line bg-panel p-4">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-bold text-ink">
                
                实时曲线
              </span>
              <div className="flex items-center gap-3 text-2xs text-dim">
                <span className="text-crit">压力</span>
                <span className="text-warn">认知负荷</span>
                <span className="text-info">效价</span>
              </div>
            </div>
            <div className="h-40 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartPoints} margin={{ top: 4, right: 8, left: -24, bottom: 0 }}>
                  <XAxis
                    dataKey="t"
                    tickFormatter={(v) => `${Math.round(Number(v))}s`}
                    tick={{ fill: '#849097', fontSize: 11 }}
                    stroke="#2f373d"
                  />
                  <YAxis domain={[0, 100]} tick={{ fill: '#849097', fontSize: 11 }} stroke="#2f373d" />
                  <Area
                    type="monotone"
                    dataKey="stress"
                    stroke="#ee7a6e"
                    fill="#ee7a6e"
                    fillOpacity={0.18}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="cogLoad"
                    stroke="#dd9f55"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="valencePct"
                    stroke="#74aee0"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Right: Live HUD Meters, Micro-expression Alerts, Live Utterances & Summary */}
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-px overflow-hidden rounded-ctl border border-line bg-line">
            <div className="bg-panel p-4">
              <div className="text-2xs text-dim">实时主导情绪</div>
              <div className={`mt-1 text-lg font-bold ${emoMeta.textClass}`}>
                {primaryFace ? emoMeta.label : '待检出'}
              </div>
              <div className="num text-2xs text-mute">
                {primaryFace ? `效价 ${primaryFace.valence >= 0 ? '+' : ''}${primaryFace.valence.toFixed(2)}` : '—'}
              </div>
            </div>

            <div className="bg-panel p-4">
              <div className="text-2xs text-dim">压力 / 认知负荷</div>
              <div className="num mt-1 text-lg font-bold text-ink">
                <span className="text-crit">{primaryFace ? Math.round(primaryFace.stress_score) : '–'}</span>
                <span className="mx-1 text-mute">/</span>
                <span className="text-warn">{primaryFace ? Math.round(primaryFace.cognitive_load_score) : '–'}</span>
              </div>
              <div className="num text-2xs text-mute">眨眼率 {blinkBpm} 次/分</div>
            </div>
          </div>

          {summaryReport && (
            <div className="panel p-4 text-xs">
              <div className="mb-1.5 flex items-center justify-between font-bold text-ink">
                <span className="flex items-center gap-1.5">
                  
                  阶段洞察（{summaryReport.provider}）
                </span>
                <span className="num text-2xs">
                  一致性 {Math.round(summaryReport.overall_congruence_score)}/100
                </span>
              </div>
              <p className="leading-relaxed text-ink">{summaryReport.emotional_arc_summary}</p>
              <p className="mt-1.5 leading-relaxed text-ink-2">
                {summaryReport.credibility_cue_assessment.summary}
              </p>
            </div>
          )}

          <div className="rounded-ctl border border-line bg-panel p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-xs font-bold text-ink">
                
                微表情
              </h3>
              <span className="num text-2xs text-dim">{alerts.length} 条</span>
            </div>
            <div className="max-h-52 divide-y divide-line overflow-y-auto pr-1">
              {alerts.length === 0 ? (
                <div className="py-4 text-xs text-mute">
                  检出瞬时皱眉、抿嘴或假笑时会列在这里
                </div>
              ) : (
                alerts.map((ev) => (
                  <div
                    key={ev.id}
                    className="py-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-crit">{ev.label_zh}</span>
                      <span className="num text-2xs text-dim">
                        {formatTime(ev.apex_t)}　{ev.person_id}　Z {ev.peak_z_score}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-ink-2">{ev.description}</p>
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="rounded-ctl border border-line bg-panel p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <h3 className="text-xs font-bold text-ink">语音与言行一致性</h3>
              <span className="num text-2xs text-dim">{utterances.length} 句</span>
            </div>
            <div className="max-h-56 divide-y divide-line overflow-y-auto pr-1">
              {utterances.length === 0 ? (
                <div className="py-4 text-xs text-mute">
                  开口说话后，每 3 秒转写一次并与表情比对
                </div>
              ) : (
                utterances.map((u) => {
                  const badge = congruenceBadge(u.congruence_score)
                  return (
                    <div
                      key={u.id}
                      className="py-2.5 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="num text-2xs text-dim">
                          {formatTime(u.start_t)}
                        </span>
                        <span className={`num rounded-ctl border px-1.5 py-0 text-2xs ${badge.className}`}>
                          一致 {Math.round(u.congruence_score)}
                        </span>
                      </div>
                      <p className="mt-1 text-ink">{u.text}</p>
                      <div className="mt-1 text-2xs text-dim">
                        {u.evidence_tags.join('，')}
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
