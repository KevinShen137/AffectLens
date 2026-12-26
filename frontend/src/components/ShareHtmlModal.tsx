import React, { useState } from 'react'
import { CheckCircle2, Download, Film, Loader2 } from 'lucide-react'
import { Modal } from './Modal'
import { downloadSessionHtmlReplay, type ShareHtmlQuality } from '../api/client'
import type { SessionAnalysisResult } from '../types/analysis'

interface Props {
  open: boolean
  session: SessionAnalysisResult | null
  onClose: () => void
}

const QUALITY_OPTIONS: {
  id: ShareHtmlQuality
  title: string
  sub: string
  mbPerMin: number
}[] = [
  {
    id: 'compact',
    title: '轻享版（480p · 适合微信 / 手机直接发）',
    sub: '体积最小，3 分钟视频约 10–14 MB，画质清晰且秒开',
    mbPerMin: 4.5,
  },
  {
    id: 'balanced',
    title: '高清分享版（720p · 推荐默认）',
    sub: '兼顾面部细节与体积，3 分钟视频约 18–24 MB，电脑手机均流畅',
    mbPerMin: 7.8,
  },
  {
    id: 'high',
    title: '超清演示版（1080p · 大屏复盘）',
    sub: '高码率保留更多微表情细节，3 分钟视频约 32–42 MB',
    mbPerMin: 13.5,
  },
  {
    id: 'none',
    title: '纯报告版（不内嵌视频 · < 2 MB）',
    sub: '保留全部微表情 2×3 网格图、逐句读心流、时间轴与四层报告',
    mbPerMin: 0,
  },
]

export const ShareHtmlModal: React.FC<Props> = ({ open, session, onClose }) => {
  const hasVideo = Boolean(session?.filename)
  const hasMesh = Boolean(session?.processing_stats?.dense_mesh_available)
  const [quality, setQuality] = useState<ShareHtmlQuality>(hasVideo ? 'balanced' : 'none')
  const [includeMesh, setIncludeMesh] = useState(hasMesh)
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState('')
  const [doneInfo, setDoneInfo] = useState<{ filename: string; sizeMb: number } | null>(null)

  if (!open || !session) return null

  const mins = Math.max(0.5, (session.duration_sec || 60) / 60)

  const handleExport = async () => {
    setExporting(true)
    setError('')
    setDoneInfo(null)
    try {
      const res = await downloadSessionHtmlReplay(session.session_id, quality, includeMesh)
      setDoneInfo(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : '导出 HTML 回放失败')
    } finally {
      setExporting(false)
    }
  }

  return (
    <Modal
      title="导出交互式 HTML 录屏回放"
      description="打包成单个离线 .html 文件发给别人，对方无需安装任何软件，双击浏览器即可像看录屏一样同步播放视频、HUD 人脸框、实时 AU、逐句读心流、2×3 微表情网格与四层报告，且支持点击任意句子跳转和倍速。"
      busy={exporting}
      onClose={onClose}
      footer={
        <>
          {error && <p role="alert" className="mr-auto text-xs text-crit">{error}</p>}
          {doneInfo && !error && (
            <span className="num mr-auto inline-flex items-center gap-1.5 text-xs text-ok">
              <CheckCircle2 className="h-3.5 w-3.5" />
              已导出 {doneInfo.filename}（{doneInfo.sizeMb} MB）
            </span>
          )}
          <button type="button" onClick={onClose} disabled={exporting} className="btn">
            关闭
          </button>
          <button type="button" onClick={handleExport} disabled={exporting} className="btn btn-primary">
            {exporting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
            {exporting ? '正在压制视频并打包 HTML…' : '生成并下载 HTML'}
          </button>
        </>
      }
    >
      <div className="space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line bg-well px-3 py-2 text-xs">
          <div className="flex items-center gap-2 text-ink">
            <Film className="h-3.5 w-3.5 text-info" />
            <span className="font-bold">{session.title}</span>
          </div>
          <span className="num text-2xs text-dim">
            时长 {(session.duration_sec / 60).toFixed(1)} 分钟 · {session.utterances.length} 句发言 ·{' '}
            {(session.inner_monologue_stream || []).length} 条读心 · {session.micro_expressions.length} 个微表情
          </span>
        </div>

        <div className="space-y-2" role="radiogroup" aria-label="导出画质与体积">
          {QUALITY_OPTIONS.map((opt) => {
            const disabled = !hasVideo && opt.id !== 'none'
            const estMb = opt.mbPerMin > 0 ? Math.max(2, Math.round(mins * opt.mbPerMin + 1.5)) : 1.5
            const active = quality === opt.id
            return (
              <button
                key={opt.id}
                type="button"
                disabled={disabled || exporting}
                onClick={() => setQuality(opt.id)}
                className={`flex w-full items-start justify-between gap-4 rounded-ctl border px-3.5 py-2.5 text-left transition-colors ${
                  active
                    ? 'border-act bg-raised text-ink'
                    : 'border-line bg-panel text-ink-2 hover:border-line-2'
                } disabled:cursor-not-allowed disabled:opacity-45`}
              >
                <div>
                  <div className="text-xs font-bold">{opt.title}</div>
                  <div className="mt-0.5 text-2xs text-dim">{opt.sub}</div>
                </div>
                <span className="num shrink-0 rounded-[2px] border border-line-2 bg-well px-2 py-0.5 text-2xs text-ink-2">
                  约 ~{estMb} MB
                </span>
              </button>
            )
          })}
        </div>

        {hasMesh && (
          <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
            <input
              type="checkbox"
              disabled={exporting}
              checked={includeMesh}
              onChange={(e) => setIncludeMesh(e.target.checked)}
            />
            一并内嵌 478 点全脸网格数据（对方在离线 HTML 里也可切换「478网格」HUD）
          </label>
        )}

        <p className="text-2xs leading-relaxed text-mute">
          提示：首次压制视频会使用 Mac 硬件编码（通常 5–15 秒），同画质再次导出会直接复用缓存秒出；导出文件 100% 离线自包含，不含任何 API Key 或外部联网请求。
        </p>
      </div>
    </Modal>
  )
}
