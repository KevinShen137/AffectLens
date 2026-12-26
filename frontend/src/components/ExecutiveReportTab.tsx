import React, { useEffect, useState } from 'react'
import { Download, Loader2, RefreshCw, Share2 } from 'lucide-react'
import type { LLMProvider, PromptProfile, SessionAnalysisResult } from '../types/analysis'
import { fetchPromptProfiles, getExportUrl } from '../api/client'
import { PROVIDER_LABELS, congruenceBadge, formatTime } from '../utils/format'

interface Props {
  session: SessionAnalysisResult
  currentTime: number
  onSeek: (t: number) => void
  onReanalyze: (provider: LLMProvider, focusContext: string, promptProfileId?: string) => Promise<void>
  onOpenShareHtml?: () => void
}

export const ExecutiveReportTab: React.FC<Props> = ({
  session,
  currentTime,
  onSeek,
  onReanalyze,
  onOpenShareHtml,
}) => {
  const { report } = session
  const [provider, setProvider] = useState<LLMProvider>(
    (report.provider as LLMProvider) || 'heuristic',
  )
  const [promptProfiles, setPromptProfiles] = useState<PromptProfile[]>([])
  const [promptProfileId, setPromptProfileId] = useState<string>(
    String(session.processing_stats?.prompt_profile_id || 'mind_reader_pro'),
  )
  const [focusContext, setFocusContext] = useState('')
  const [reanalyzing, setReanalyzing] = useState(false)
  const [err, setErr] = useState('')

  useEffect(() => {
    fetchPromptProfiles()
      .then((res) => {
        setPromptProfiles(res.profiles)
        if (!session.processing_stats?.prompt_profile_id && res.active_profile_id) {
          setPromptProfileId(res.active_profile_id)
        }
      })
      .catch(() => {})
  }, [session.session_id])

  const badge = congruenceBadge(report.overall_congruence_score)

  const handleRun = async () => {
    setReanalyzing(true)
    setErr('')
    try {
      await onReanalyze(provider, focusContext, promptProfileId)
    } catch (e) {
      setErr(e instanceof Error ? e.message : '重新推理失败')
    } finally {
      setReanalyzing(false)
    }
  }

  const credibility = report.credibility_cue_assessment
  const momentList = (
    title: string,
    moments: typeof credibility.key_incongruence_moments,
    color: string,
    mark: string,
  ) =>
    moments.length > 0 && (
      <div className="mt-5">
        <h4 className={`text-xs font-bold ${color}`}>{title}</h4>
        <ul className="mt-1.5 divide-y divide-line border-y border-line">
          {moments.map((m, idx) => {
            const isNear = Math.abs(m.timestamp - currentTime) <= 2.5
            return (
              <li key={idx}>
                <button
                  type="button"
                  aria-current={isNear || undefined}
                  onClick={() => onSeek(Math.max(0, m.timestamp - 0.5))}
                  className={`grid w-full grid-cols-[84px_1fr] gap-3 px-2 py-2.5 text-left transition-colors ${
                    isNear ? 'bg-raised' : 'hover:bg-raised/60'
                  }`}
                >
                  <span className="num flex items-start gap-2 text-xs text-ink-2">
                    <span className={`mt-1 h-2.5 w-[3px] shrink-0 ${isNear ? 'bg-white' : mark}`} />
                    <span>
                      {formatTime(m.timestamp)}
                      <span className="block text-2xs text-dim">{m.person_id}</span>
                    </span>
                  </span>
                  <span>
                    <span className="block text-xs font-bold text-ink">{m.label}</span>
                    <span className="mt-0.5 block text-xs leading-relaxed text-dim">{m.evidence}</span>
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      </div>
    )

  const stats = session.processing_stats || {}
  const stage1Label = String(stats.stage1_asr_model || stats.asr_backend || '')
  const neuralAuLabel = String(stats.neural_au_backend || '')
  const smirk3dLabel = String(stats.smirk_3d_backend || '')
  const vlmVerifiedCount =
    typeof stats.stage2_vlm_verified_count === 'number'
      ? stats.stage2_vlm_verified_count
      : session.micro_expressions.filter((m) => Boolean(m.cloud_vlm_note)).length
  const vlmStatus = String(stats.stage2_vlm_status || '')
  const vlmModel = String(stats.stage2_vlm_model || stats.vision_verify || '')
  const vlmError = String(stats.stage2_vlm_error || '')
  const vlmFailed = vlmStatus === 'failed' || (vlmModel !== '' && vlmModel !== 'local' && vlmModel !== '仅本地量化' && vlmVerifiedCount === 0 && session.micro_expressions.length > 0)

  return (
    <section aria-label="心理洞察报告" className="@container bg-panel">
      <div className="panel-head">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="panel-title">心理洞察报告</h2>
          <span className="num truncate text-2xs text-dim">
            {stage1Label ? `语音 ${stage1Label} · ` : ''}
            {neuralAuLabel && neuralAuLabel !== 'off' ? `${neuralAuLabel.split(' · ')[0]} · ` : ''}
            {smirk3dLabel && !smirk3dLabel.startsWith('off') ? `SMIRK 3D · ` : ''}
            {vlmVerifiedCount > 0
              ? `视觉精核 ${vlmModel} (${vlmVerifiedCount}条) · `
              : vlmFailed
                ? `视觉精核未生效(${vlmError || vlmModel}) · `
                : ''}
            推理 {report.provider} {report.model_name}
          </span>
        </div>
        <div className="flex items-center gap-1">
          {onOpenShareHtml && (
            <button type="button" onClick={onOpenShareHtml} className="btn btn-sm">
              <Share2 className="h-3.5 w-3.5" />
              导出回放 HTML
            </button>
          )}
          <a href={getExportUrl(session.session_id, 'markdown')} download className="btn btn-sm btn-quiet">
            <Download className="h-3.5 w-3.5" />
            导出 Markdown
          </a>
          <a href={getExportUrl(session.session_id, 'json')} download className="btn btn-sm btn-quiet">
            <Download className="h-3.5 w-3.5" />
            导出 JSON
          </a>
        </div>
      </div>

      <div className="grid gap-px bg-line @4xl:grid-cols-[340px_1fr]">
        <div className="bg-panel p-5">
          <dl className="space-y-4">
            {[
              { label: '言行一致性', value: report.overall_congruence_score, color: badge.barColor, note: badge.label },
              { label: '平均压力', value: report.overall_stress_score, color: 'var(--color-crit)', note: '' },
              { label: '平均认知负荷', value: report.overall_cognitive_load, color: 'var(--color-warn)', note: '' },
            ].map((m) => (
              <div key={m.label}>
                <div className="flex items-baseline justify-between">
                  <dt className="text-xs text-dim">
                    {m.label}
                    {m.note && <span className="ml-2" style={{ color: m.color }}>{m.note}</span>}
                  </dt>
                  <dd className="num text-xl leading-none font-bold text-ink">{Math.round(m.value)}</dd>
                </div>
                <div className="mt-2 h-1 bg-line">
                  <div className="h-full" style={{ width: `${Math.min(100, m.value)}%`, backgroundColor: m.color }} />
                </div>
              </div>
            ))}
          </dl>
          <p className="mt-5 text-2xs leading-relaxed text-mute">{report.disclaimer}</p>
        </div>

        <div className="bg-panel p-5">
          <h3 className="text-sm font-bold text-ink">第一层 · 表层情绪脉络</h3>
          <p className="mt-2 max-w-[72ch] text-[13px] leading-[1.75] text-ink-2">{report.emotional_arc_summary}</p>
          {report.inner_monologue_summary && (
            <div className="mt-4 border-l-2 border-alt bg-ground px-3.5 py-2.5">
              <div className="text-2xs font-bold text-alt">核心读心总括</div>
              <p className="mt-1 max-w-[72ch] text-[13px] leading-[1.7] text-ink">{report.inner_monologue_summary}</p>
            </div>
          )}
          {Object.keys(report.per_person_profiles).length > 0 && (
            <dl className="mt-4 space-y-3 border-t border-line pt-4">
              {Object.entries(report.per_person_profiles).map(([pid, txt]) => (
                <div key={pid} className="grid grid-cols-[64px_1fr] gap-3 text-xs leading-relaxed">
                  <dt className="font-bold text-ink">{pid}</dt>
                  <dd className="max-w-[72ch] text-ink-2">{txt}</dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      </div>

      <div className="grid gap-px border-t border-line bg-line @4xl:grid-cols-2">
        <div className="bg-panel p-5">
          <h3 className="text-sm font-bold text-ink">第二层 · 深层潜台词与脑内想法推演</h3>
          <div className="mt-3 divide-y divide-line border-y border-line">
            {report.inferred_thoughts_and_subtext.map((item, idx) => {
              const isNearNow = item.timestamps.some((ts) => Math.abs(ts - currentTime) <= 2.5)
              return (
                <div key={idx} className={`relative px-3 py-3 transition-colors ${isNearNow ? 'bg-raised' : ''}`}>
                  {isNearNow && <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-white" />}
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="text-[13px] font-bold text-ink">
                      {item.title}
                      <span className="ml-2 text-2xs font-normal text-mute">
                        {{ high: '高把握', medium: '中等把握', low: '低把握' }[item.confidence]}
                      </span>
                    </span>
                    <span className="flex flex-wrap gap-1">
                      {item.timestamps.map((ts, ti) => (
                        <button key={ti} type="button" onClick={() => onSeek(Math.max(0, ts - 0.5))} className="tag num hover:border-act hover:text-ink">
                          {formatTime(ts)}
                        </button>
                      ))}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-ink-2">{item.detail}</p>
                </div>
              )
            })}
          </div>

          {report.defense_mechanisms_and_needs && report.defense_mechanisms_and_needs.length > 0 && (
            <>
              <h3 className="mt-6 text-sm font-bold text-ink">第三层 · 心理防御机制与真实诉求</h3>
              <div className="mt-3 divide-y divide-line border-y border-line">
                {report.defense_mechanisms_and_needs.map((item, idx) => {
                  const isNearNow = item.timestamps.some((ts) => Math.abs(ts - currentTime) <= 2.5)
                  return (
                    <div key={idx} className={`relative px-3 py-3 transition-colors ${isNearNow ? 'bg-raised' : ''}`}>
                      {isNearNow && <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-white" />}
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="text-[13px] font-bold text-ink">
                          {item.title}
                          <span className="ml-2 text-2xs font-normal text-mute">
                            {{ high: '高把握', medium: '中等把握', low: '低把握' }[item.confidence]}
                          </span>
                        </span>
                        <span className="flex flex-wrap gap-1">
                          {item.timestamps.map((ts, ti) => (
                            <button key={ti} type="button" onClick={() => onSeek(Math.max(0, ts - 0.5))} className="tag num hover:border-act hover:text-ink">
                              {formatTime(ts)}
                            </button>
                          ))}
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-ink-2">{item.detail}</p>
                    </div>
                  )
                })}
              </div>
            </>
          )}

          {report.communication_insights.length > 0 && (
            <>
              <h3 className="mt-6 text-sm font-bold text-ink">沟通与博弈建议</h3>
              <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-ink-2 marker:text-mute">
                {report.communication_insights.map((ins, i) => (
                  <li key={i}>{ins}</li>
                ))}
              </ul>
            </>
          )}
        </div>

        <div className="bg-panel p-5">
          <h3 className="text-sm font-bold text-ink">第四层 · 可信度线索与破绽核查</h3>
          <p className="mt-2 text-xs leading-relaxed text-ink-2">{credibility.summary}</p>
          {momentList('需要回看的反差时刻', credibility.key_incongruence_moments, 'text-crit', 'bg-crit')}
          {momentList('言行一致的时刻', credibility.high_congruence_moments, 'text-ok', 'bg-ok')}
          {credibility.benign_alternatives.length > 0 && (
            <div className="mt-5">
              <h4 className="text-xs font-bold text-ink-2">也可能只是</h4>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs leading-relaxed text-dim marker:text-mute">
                {credibility.benign_alternatives.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-line bg-ground px-5 py-4">
        <div className="grid items-end gap-3 @3xl:grid-cols-[260px_220px_1fr_auto]">
          <label className="min-w-0">
            <span className="field-label">换个模型重新推理（不重跑视频）</span>
            <select value={provider} onChange={(e) => setProvider(e.target.value as LLMProvider)} className="field w-full">
              {Object.entries(PROVIDER_LABELS).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className="min-w-0">
            <span className="field-label">Prompt 读心方案（同步重生成实时读心流）</span>
            <select value={promptProfileId} onChange={(e) => setPromptProfileId(e.target.value)} className="field w-full">
              {promptProfiles.length > 0 ? (
                promptProfiles.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))
              ) : (
                <option value={promptProfileId}>{String(session.processing_stats?.prompt_profile_name || '读心侧写师（默认推荐）')}</option>
              )}
            </select>
          </label>
          <label className="min-w-0">
            <span className="field-label">背景或追问（可选）</span>
            <input
              value={focusContext}
              onChange={(e) => setFocusContext(e.target.value)}
              placeholder="例如：重点判断对方的回答是否留有余地"
              className="field w-full"
            />
          </label>
          <button type="button" disabled={reanalyzing} onClick={handleRun} className="btn btn-primary">
            {reanalyzing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
            {reanalyzing ? '正在读心推理…' : '重新推理'}
          </button>
        </div>
        {err && <p role="alert" className="mt-2 text-xs text-crit">{err}</p>}
      </div>
    </section>
  )
}
