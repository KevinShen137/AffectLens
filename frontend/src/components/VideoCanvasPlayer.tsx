import { nearestPoint } from '../utils/timeline'
import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Minus,
  Pause,
  Play,
  Plus,
  VideoOff,
} from 'lucide-react'
import type { FaceMeshPayload, FrameOverlaySample } from '../types/analysis'
import { fetchSessionFaceMesh } from '../api/client'
import { drawDenseFaceMesh478 } from '../utils/faceMeshTopology'
import { EMOTION_META, duchenneBadge, formatTime } from '../utils/format'
import { HUD_FONT, PALETTE, strokeReticle } from '../utils/palette'

type LandmarkHudMode = 'off' | 'compact' | 'mesh478'

interface Props {
  sessionId?: string
  denseMeshAvailable?: boolean
  videoUrl: string | null
  videoWidth?: number
  videoHeight?: number
  durationSec: number
  overlays: FrameOverlaySample[]
  currentTime: number
  seekRequest: { t: number; seq: number } | null
  selectedPersonId: string | 'auto'
  fillWindow?: boolean
  onTimeUpdate: (t: number) => void
  onAspectKnown?: (ratio: number) => void
}

function findNearestOverlay(
  overlays: FrameOverlaySample[],
  t: number,
): FrameOverlaySample | null {
  const best = nearestPoint(overlays, t)
  if (!best) return null
  return Math.abs(best.t - t) <= 0.45 ? best : null
}

/** Starting frame height that leaves the timeline visible below the video on the current screen. */
const defaultBoxHeight = (portrait: boolean) =>
  Math.round(Math.max(300, Math.min(portrait ? 640 : 700, window.innerHeight - (portrait ? 440 : 490))))

export const VideoCanvasPlayer: React.FC<Props> = ({
  sessionId,
  denseMeshAvailable = false,
  videoUrl,
  videoWidth = 0,
  videoHeight = 0,
  durationSec,
  overlays,
  currentTime,
  seekRequest,
  selectedPersonId,
  fillWindow = false,
  onTimeUpdate,
  onAspectKnown,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [proxyFor, setProxyFor] = useState<string | null>(null)
  const [failedFor, setFailedFor] = useState<string | null>(null)
  const [frameSize, setFrameSize] = useState({ w: 0, h: 0 })
  const useProxy = !!videoUrl && proxyFor === videoUrl
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const observer = new ResizeObserver(([entry]) =>
      setFrameSize({ w: Math.round(entry.contentRect.width), h: Math.round(entry.contentRect.height) }),
    )
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [videoUrl])

  const [playing, setPlaying] = useState(false)
  const [rate, setRate] = useState(1.0)
  const [showHud, setShowHud] = useState(true)
  const [landmarkMode, setLandmarkMode] = useState<LandmarkHudMode>('compact')
  const [faceMeshData, setFaceMeshData] = useState<FaceMeshPayload | null>(null)
  const [meshLoading, setMeshLoading] = useState(false)
  const [meshUnavailable, setMeshUnavailable] = useState(false)

  useEffect(() => {
    setFaceMeshData(null)
    setMeshUnavailable(false)
  }, [sessionId])

  useEffect(() => {
    if (landmarkMode !== 'mesh478' || !sessionId || faceMeshData || meshLoading || meshUnavailable) return
    let alive = true
    setMeshLoading(true)
    fetchSessionFaceMesh(sessionId)
      .then((payload) => {
        if (!alive) return
        if (payload && payload.samples?.length) {
          setFaceMeshData(payload)
        } else {
          setMeshUnavailable(true)
        }
      })
      .catch(() => {
        if (alive) setMeshUnavailable(true)
      })
      .finally(() => {
        if (alive) setMeshLoading(false)
      })
    return () => {
      alive = false
    }
  }, [landmarkMode, sessionId, faceMeshData, meshLoading, meshUnavailable])
  const [naturalDim, setNaturalDim] = useState<{ w: number; h: number }>({
    w: videoWidth || 16,
    h: videoHeight || 9,
  })
  // Proportional height control in docked mode (pixels) so user can scale video freely with ZERO black bars
  const isPortrait = naturalDim.h > naturalDim.w * 1.05
  const [boxHeightPx, setBoxHeightPx] = useState<number>(() => defaultBoxHeight(isPortrait))

  useEffect(() => {
    if (videoWidth > 0 && videoHeight > 0) {
      setNaturalDim({ w: videoWidth, h: videoHeight })
      onAspectKnown?.(videoWidth / videoHeight)
      setBoxHeightPx(defaultBoxHeight(videoHeight > videoWidth * 1.05))
    }
  }, [videoWidth, videoHeight, onAspectKnown])

  useEffect(() => {
    if (!seekRequest) return
    const v = videoRef.current
    if (v) {
      v.currentTime = Math.max(0, Math.min(durationSec || v.duration || 9999, seekRequest.t))
      onTimeUpdate(v.currentTime)
    } else {
      onTimeUpdate(seekRequest.t)
    }
  }, [seekRequest, durationSec, onTimeUpdate])

  useEffect(() => {
    const v = videoRef.current
    if (v) v.playbackRate = rate
  }, [rate])

  // Smooth ~15Hz clock while playing
  useEffect(() => {
    if (!playing) return
    let rafId = 0
    let lastEmit = 0
    const tick = (now: number) => {
      const v = videoRef.current
      if (v && !v.paused && now - lastEmit >= 65) {
        lastEmit = now
        onTimeUpdate(v.currentTime)
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [playing, onTimeUpdate])

  const activeSample = useMemo(
    () => findNearestOverlay(overlays, currentTime),
    [overlays, currentTime],
  )

  const activeMeshSample = useMemo(() => {
    if (landmarkMode !== 'mesh478' || !faceMeshData?.samples?.length) return null
    const best = nearestPoint(faceMeshData.samples, currentTime)
    if (!best) return null
    return Math.abs(best.t - currentTime) <= 0.45 ? best : null
  }, [landmarkMode, faceMeshData, currentTime])

  // Draw crisp HUD overlays aligned directly to the exact video dimensions (zero letterbox drift)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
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

    if (!showHud || !activeSample) return

    const v = videoRef.current
    let ox = 0
    let oy = 0
    let rw = cw
    let rh = ch
    if (v && v.videoWidth > 0 && v.videoHeight > 0) {
      const videoAspect = v.videoWidth / v.videoHeight
      const boxAspect = cw / ch
      if (videoAspect > boxAspect) {
        rw = cw
        rh = cw / videoAspect
        oy = (ch - rh) / 2
      } else {
        rh = ch
        rw = ch * videoAspect
        ox = (cw - rw) / 2
      }
    }

    for (const face of activeSample.faces) {
      const isFocused =
        selectedPersonId === 'auto'
          ? face.is_active_speaker || activeSample.faces.length <= 2
          : face.person_id === selectedPersonId

      const x1 = ox + face.bbox.x1 * rw
      const y1 = oy + face.bbox.y1 * rh
      const x2 = ox + face.bbox.x2 * rw
      const y2 = oy + face.bbox.y2 * rh
      const bw = x2 - x1
      const bh = y2 - y1

      const emoMeta = EMOTION_META[face.dominant_emotion] || EMOTION_META.neutral
      const strokeColor = face.is_active_speaker
        ? PALETTE.now
        : isFocused
          ? emoMeta.color
          : 'rgba(155, 167, 173, 0.6)'

      ctx.save()
      ctx.strokeStyle = strokeColor
      ctx.lineWidth = face.is_active_speaker ? 3 : isFocused ? 2 : 1.25
      strokeReticle(ctx, x1, y1, bw, bh)

      if (landmarkMode === 'mesh478' && activeMeshSample && faceMeshData) {
        const meshFace =
          activeMeshSample.faces.find((mf) => mf.person_id === face.person_id) ||
          (activeSample.faces.length === 1 && activeMeshSample.faces.length === 1 ? activeMeshSample.faces[0] : null)
        if (meshFace) {
          drawDenseFaceMesh478(
            ctx,
            meshFace.pts,
            faceMeshData.scale,
            ox,
            oy,
            rw,
            rh,
            strokeColor,
            isFocused,
          )
        }
      }

      if (landmarkMode !== 'off' && face.landmarks_preview.length > 0) {
        if (landmarkMode === 'compact' || !activeMeshSample) {
          ctx.fillStyle = isFocused ? 'rgba(233, 237, 238, 0.85)' : 'rgba(155, 167, 173, 0.5)'
          for (const [lx, ly] of face.landmarks_preview) {
            ctx.beginPath()
            ctx.arc(ox + lx * rw, oy + ly * rh, isFocused ? 1.5 : 1.1, 0, Math.PI * 2)
            ctx.fill()
          }
        }
        if (face.landmarks_preview.length >= 8) {
          const [ix1, iy1] = face.landmarks_preview[6]
          const [ix2, iy2] = face.landmarks_preview[7]
          const gx0 = ox + ((ix1 + ix2) / 2) * rw
          const gy0 = oy + ((iy1 + iy2) / 2) * rh
          const len = Math.max(18, bw * 0.24)
          ctx.strokeStyle = face.gaze.aversion_deg >= 22 ? PALETTE.warn : PALETTE.info
          ctx.lineWidth = 2
          ctx.beginPath()
          ctx.moveTo(gx0, gy0)
          ctx.lineTo(gx0 + face.gaze.x * len, gy0 - face.gaze.y * len)
          ctx.stroke()
        }
      }

      // Tags are clamped inside the rendered video bounds
      const tagText = `${face.person_id}${face.is_active_speaker ? ' 发言' : ''}  ${emoMeta.label} ${Math.round(face.emotion_confidence * 100)}%`
      ctx.font = `700 11px ${HUD_FONT}`
      const tw = Math.min(rw - 8, ctx.measureText(tagText).width + 20)
      const lx = Math.max(ox + 4, Math.min(ox + rw - tw - 4, x1))
      const ly = Math.max(oy + 4, y1 - 23)
      ctx.fillStyle = face.is_active_speaker ? PALETTE.now : 'rgba(16, 19, 21, 0.85)'
      ctx.fillRect(lx, ly, tw, 18)
      ctx.fillStyle = emoMeta.color
      ctx.fillRect(lx, ly, 4, 18)
      ctx.fillStyle = face.is_active_speaker ? '#14181b' : PALETTE.ink
      ctx.fillText(tagText, lx + 10, ly + 13, tw - 14)

      if (isFocused) {
        const dBadge = duchenneBadge(face.duchenne_label)
        const subText = `压力 ${Math.round(face.stress_score)}  负荷 ${Math.round(face.cognitive_load_score)}${dBadge ? `  ${dBadge.text}` : ''}`
        ctx.font = `400 11px ${HUD_FONT}`
        const sw = Math.min(rw - 8, ctx.measureText(subText).width + 12)
        const sx = Math.max(ox + 4, Math.min(ox + rw - sw - 4, x1))
        const sy = Math.min(oy + rh - 22, y2 + 5)
        ctx.fillStyle = 'rgba(16, 19, 21, 0.85)'
        ctx.fillRect(sx, sy, sw, 18)
        ctx.fillStyle = PALETTE.ink
        ctx.fillText(subText, sx + 6, sy + 13, sw - 10)
      }
      ctx.restore()
    }
  }, [activeSample, activeMeshSample, faceMeshData, showHud, landmarkMode, selectedPersonId, boxHeightPx, frameSize, naturalDim])

  const togglePlay = () => {
    const v = videoRef.current
    if (!v) return
    if (v.paused) v.play().catch(() => {})
    else v.pause()
  }

  const stepFrame = (delta: number) => {
    const v = videoRef.current
    const next = Math.max(0, Math.min(durationSec, currentTime + delta))
    if (v) {
      v.pause()
      v.currentTime = next
    }
    onTimeUpdate(next)
  }

  const startCornerScale = (e: React.PointerEvent) => {
    e.preventDefault()
    const startY = e.clientY
    const startH = frameSize.h || boxHeightPx
    const onMove = (ev: PointerEvent) => {
      setBoxHeightPx(Math.max(240, Math.min(820, Math.round(startH + (ev.clientY - startY)))))
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  const ratio = naturalDim.w / Math.max(1, naturalDim.h)
  // Step from the height actually on screen, which the column width may already be limiting.
  const zoomBy = (delta: number) =>
    setBoxHeightPx((h) => Math.max(240, Math.min(820, Math.min(h, frameSize.h || h) + delta)))

  return (
    <div className={`@container flex flex-col bg-panel ${fillWindow ? 'h-full w-full overflow-hidden' : ''}`}>
      <div
        className={`relative flex w-full items-center justify-center ${
          fillWindow ? 'min-h-0 flex-1' : 'bg-ground'
        }`}
      >
        {videoUrl ? (
          <div
            style={
              fillWindow
                ? { width: '100%', height: '100%' }
                : {
                    // Width is the only driver; height always follows the source ratio, so no letterboxing.
                    aspectRatio: `${naturalDim.w} / ${naturalDim.h}`,
                    width: `min(100%, ${Math.round(boxHeightPx * ratio)}px)`,
                  }
            }
            className="relative overflow-hidden"
          >
            <video
              ref={videoRef}
              src={useProxy ? videoUrl + '?proxy=true' : videoUrl}
              onError={() => {
                setPlaying(false)
                if (useProxy) setFailedFor(videoUrl)
                else setProxyFor(videoUrl)
              }}
              playsInline
              onLoadedMetadata={(e) => {
                e.currentTarget.playbackRate = rate
                setFailedFor(null)
                const vw = e.currentTarget.videoWidth
                const vh = e.currentTarget.videoHeight
                if (vw > 0 && vh > 0) {
                  setNaturalDim({ w: vw, h: vh })
                  onAspectKnown?.(vw / vh)
                }
              }}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => setPlaying(false)}
              onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
              onClick={togglePlay}
              className="block h-full w-full cursor-pointer object-contain"
            />
            <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
            {useProxy && (
              <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-well/85 px-3 py-1.5 text-center text-xs text-ink">
                {failedFor === videoUrl ? '视频无法播放，时间轴和报告仍可查看' : '原片无法解码，已切换到 H.264 兼容副本'}
              </div>
            )}
            {!fillWindow && (
              <div
                onPointerDown={startCornerScale}
                title="拖动，等比缩放视频"
                className="absolute right-0 bottom-0 z-20 flex h-6 w-6 cursor-nwse-resize touch-none items-end justify-end p-1 text-white/70 hover:text-white"
              >
                <svg viewBox="0 0 12 12" className="h-3.5 w-3.5">
                  <path d="M10.5 3v7.5H3" stroke="currentColor" strokeWidth="2" fill="none" />
                </svg>
              </div>
            )}
          </div>
        ) : (
          <div className="flex h-64 flex-col items-center justify-center gap-3 p-4 text-dim">
            <VideoOff className="h-7 w-7" />
            <span className="text-xs">这次会话没有录像，拖动时间轴即可复盘</span>
          </div>
        )}
      </div>

      {/* Fixed height: StudioWindow relies on it to keep the frame ratio exact */}
      <div className="flex h-[46px] shrink-0 items-center justify-between gap-3 overflow-hidden border-t border-line px-3">
        <div className="flex shrink-0 items-center gap-2">
          {videoUrl && (
            <button
              type="button"
              onClick={togglePlay}
              className="btn btn-primary btn-icon"
              title={playing ? '暂停' : '播放'}
              aria-label={playing ? '暂停' : '播放'}
            >
              {playing ? <Pause className="h-3.5 w-3.5 fill-current" /> : <Play className="h-3.5 w-3.5 fill-current" />}
            </button>
          )}
          <div className="seg num">
            <button type="button" onClick={() => stepFrame(-0.2)} title="后退 0.2 秒">-0.2s</button>
            <button type="button" onClick={() => stepFrame(0.2)} title="前进 0.2 秒">+0.2s</button>
          </div>
          {fillWindow && (
            <span className="num hidden text-xs text-ink-2 @min-[330px]:inline">{formatTime(currentTime)}</span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {!fillWindow && videoUrl && (
            <div className="hidden items-center gap-1 text-2xs @min-[620px]:flex">
              <button type="button" onClick={() => zoomBy(-60)} className="btn btn-quiet btn-icon" title="等比缩小视频" aria-label="等比缩小视频">
                <Minus className="h-3.5 w-3.5" />
              </button>
              <span className="num text-dim">{frameSize.w}×{frameSize.h}</span>
              <button type="button" onClick={() => zoomBy(60)} className="btn btn-quiet btn-icon" title="等比放大视频" aria-label="等比放大视频">
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {videoUrl && (
            <div className="seg num hidden @min-[470px]:inline-flex" role="group" aria-label="播放速度">
              {[0.25, 0.5, 1.0, 1.5].map((r) => (
                <button key={r} type="button" aria-pressed={rate === r} onClick={() => setRate(r)}>
                  {r}×
                </button>
              ))}
            </div>
          )}

          <div className="flex items-center gap-1">
            <button type="button" aria-pressed={showHud} onClick={() => setShowHud((v) => !v)} className="toggle" title="显示人脸框与读数">
              HUD
            </button>
            {showHud && (
              <div className="seg hidden @min-[290px]:inline-flex" role="group" aria-label="人脸标点模式">
                <button
                  type="button"
                  aria-pressed={landmarkMode === 'off'}
                  onClick={() => setLandmarkMode('off')}
                  title="隐藏面部关键点"
                >
                  关
                </button>
                <button
                  type="button"
                  aria-pressed={landmarkMode === 'compact'}
                  onClick={() => setLandmarkMode('compact')}
                  title="简洁 18 个核心关键点与视线"
                >
                  18点
                </button>
                <button
                  type="button"
                  aria-pressed={landmarkMode === 'mesh478'}
                  onClick={() => setLandmarkMode('mesh478')}
                  title={
                    meshUnavailable
                      ? '该历史会话未存 478 网格（重跑新视频即可启用）'
                      : denseMeshAvailable
                        ? '完整 MediaPipe 478 点 3D 人脸拓扑网格'
                        : '加载并显示完整 478 点人脸拓扑网格'
                  }
                >
                  {meshLoading ? '加载…' : '478网格'}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
