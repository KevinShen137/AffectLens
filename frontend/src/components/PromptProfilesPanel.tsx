import React, { useEffect, useState } from 'react'
import { Check, Copy, Download, Loader2, Plus, RotateCcw, Save, Trash2 } from 'lucide-react'
import type { PromptProfile } from '../types/analysis'
import {
  activatePromptProfile,
  deleteOrResetPromptProfile,
  exportPromptShareCode,
  fetchPromptProfiles,
  importPromptShareCode,
  savePromptProfile,
} from '../api/client'

interface Props {
  onStatus?: (res: { ok: boolean; message: string }) => void
  onActiveChanged?: (profileId: string) => void
}

export const PromptProfilesPanel: React.FC<Props> = ({ onStatus, onActiveChanged }) => {
  const [profiles, setProfiles] = useState<PromptProfile[]>([])
  const [activeId, setActiveId] = useState<string>('mind_reader_pro')
  const [selectedId, setSelectedId] = useState<string>('mind_reader_pro')
  const [draft, setDraft] = useState<PromptProfile | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [importOpen, setImportOpen] = useState(false)
  const [importText, setImportText] = useState('')
  const [activeEditorTab, setActiveEditorTab] = useState<'step4' | 'step3' | 'track_b'>('step4')

  const loadAll = async (pickId?: string) => {
    setLoading(true)
    try {
      const res = await fetchPromptProfiles()
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      const target =
        res.profiles.find((p) => p.id === (pickId || selectedId)) ||
        res.profiles.find((p) => p.id === res.active_profile_id) ||
        res.profiles[0]
      if (target) {
        setSelectedId(target.id)
        setDraft({ ...target })
      }
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '加载 Prompt 方案失败' })
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadAll()
  }, [])

  const selectProfile = (p: PromptProfile) => {
    setSelectedId(p.id)
    setDraft({ ...p })
  }

  const handleActivate = async (id: string) => {
    setBusy(true)
    try {
      const res = await activatePromptProfile(id)
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      onActiveChanged?.(res.active_profile_id)
      const name = res.profiles.find((p) => p.id === id)?.name || id
      onStatus?.({ ok: true, message: `已切换当前生效方案为「${name}」` })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '切换失败' })
    } finally {
      setBusy(false)
    }
  }

  const handleSaveCurrent = async (activate = false) => {
    if (!draft) return
    setBusy(true)
    try {
      const res = await savePromptProfile(draft, activate)
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      setSelectedId(res.saved.id)
      setDraft({ ...res.saved })
      if (activate) onActiveChanged?.(res.active_profile_id)
      onStatus?.({
        ok: true,
        message: activate
          ? `已保存「${res.saved.name}」并设为当前生效方案`
          : `已保存对「${res.saved.name}」的修改`,
      })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '保存失败' })
    } finally {
      setBusy(false)
    }
  }

  const handleSaveAsNew = async () => {
    if (!draft) return
    const newName = window.prompt('输入新方案名称（就像保存一套游戏准星配置）：', `${draft.name} · 自定义`)
    if (!newName || !newName.trim()) return
    setBusy(true)
    try {
      const res = await savePromptProfile(
        {
          ...draft,
          id: '',
          name: newName.trim(),
          builtin: false,
        },
        true,
      )
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      setSelectedId(res.saved.id)
      setDraft({ ...res.saved })
      onActiveChanged?.(res.active_profile_id)
      onStatus?.({ ok: true, message: `已新建并启用自定义方案「${res.saved.name}」` })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '另存失败' })
    } finally {
      setBusy(false)
    }
  }

  const handleDeleteOrReset = async () => {
    if (!draft) return
    const promptMsg = draft.builtin
      ? `确定把内置预设「${draft.name}」恢复为出厂默认 Prompt 吗？`
      : `确定永久删除自定义方案「${draft.name}」吗？`
    if (!window.confirm(promptMsg)) return
    setBusy(true)
    try {
      const res = await deleteOrResetPromptProfile(draft.id)
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      onActiveChanged?.(res.active_profile_id)
      const next =
        res.profiles.find((p) => p.id === draft.id) ||
        res.profiles.find((p) => p.id === res.active_profile_id) ||
        res.profiles[0]
      if (next) {
        setSelectedId(next.id)
        setDraft({ ...next })
      }
      onStatus?.({
        ok: true,
        message: draft.builtin ? `已恢复「${draft.name}」出厂默认` : `已删除方案「${draft.name}」`,
      })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '操作失败' })
    } finally {
      setBusy(false)
    }
  }

  const handleCopyShareCode = async () => {
    if (!draft) return
    setBusy(true)
    try {
      const res = await exportPromptShareCode(draft.id)
      await navigator.clipboard.writeText(res.code)
      onStatus?.({ ok: true, message: `已复制「${draft.name}」的方案分享码（AFL-...），可直接发给朋友或备份` })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '导出分享码失败' })
    } finally {
      setBusy(false)
    }
  }

  const handleImportCode = async () => {
    if (!importText.trim()) return
    setBusy(true)
    try {
      const res = await importPromptShareCode(importText.trim(), true)
      setProfiles(res.profiles)
      setActiveId(res.active_profile_id)
      setSelectedId(res.saved.id)
      setDraft({ ...res.saved })
      setImportText('')
      setImportOpen(false)
      onActiveChanged?.(res.active_profile_id)
      onStatus?.({ ok: true, message: `已导入并启用方案「${res.saved.name}」` })
    } catch (e) {
      onStatus?.({ ok: false, message: e instanceof Error ? e.message : '分享码无效' })
    } finally {
      setBusy(false)
    }
  }

  if (loading || !draft) {
    return (
      <div className="flex items-center gap-2 py-8 text-xs text-dim">
        <Loader2 className="h-4 w-4 animate-spin" />
        正在加载 Prompt 方案库…
      </div>
    )
  }

  const isSelectedActive = draft.id === activeId

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-[13px] font-bold text-ink">Prompt 方案库（可查看、微调、另存与导入分享码）</h3>
          <p className="mt-0.5 text-2xs text-dim">
            选中任一方案即可查看或改写实际发送给 API 的 3 段 Prompt；也可像游戏准星一样保存多套自定义方案并随时切换，在报告页点「重新推理」无需重跑视频即可立换风格。
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          <button type="button" disabled={busy} onClick={() => setImportOpen((v) => !v)} className="btn btn-sm">
            <Download className="h-3.5 w-3.5" />
            导入分享码
          </button>
          <button type="button" disabled={busy} onClick={handleSaveAsNew} className="btn btn-sm">
            <Plus className="h-3.5 w-3.5" />
            另存为新方案
          </button>
        </div>
      </div>

      {importOpen && (
        <div className="space-y-2 rounded-ctl border border-line-2 bg-well p-3">
          <label className="field-label">粘贴方案分享码（AFL-... 或 JSON）</label>
          <div className="flex gap-2">
            <input
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder="AFL-eJz..."
              className="field num min-w-0 flex-1"
            />
            <button type="button" disabled={busy || !importText.trim()} onClick={handleImportCode} className="btn btn-primary btn-sm">
              导入并启用
            </button>
          </div>
        </div>
      )}

      {/* Profile Slots Strip */}
      <div className="grid gap-px overflow-hidden rounded-ctl border border-line-2 bg-line-2 sm:grid-cols-2 lg:grid-cols-3">
        {profiles.map((p) => {
          const isSel = p.id === selectedId
          const isAct = p.id === activeId
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => selectProfile(p)}
              aria-pressed={isSel}
              className={`relative flex flex-col justify-between p-3 text-left transition-colors focus-visible:-outline-offset-2 ${
                isSel ? 'bg-raised' : 'bg-panel hover:bg-raised/60'
              }`}
            >
              {isSel && <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-act" />}
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-xs font-bold text-ink">{p.name}</span>
                {isAct ? (
                  <span className="shrink-0 rounded-[2px] bg-act px-1.5 text-2xs font-bold text-act-ink">当前启用</span>
                ) : (
                  <span className="shrink-0 text-2xs text-mute">{p.builtin ? '预设' : '自定义'}</span>
                )}
              </div>
              <span className="mt-1 line-clamp-2 text-2xs leading-relaxed text-dim">{p.description || '自定义 Prompt 方案'}</span>
            </button>
          )
        })}
      </div>

      {/* Selected Profile Editor */}
      <div className="space-y-4 rounded-ctl border border-line bg-ground p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-bold text-ink">正在编辑：{draft.name}</span>
            <span className="tag">{draft.builtin ? '官方预设' : '自定义槽位'}</span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {!isSelectedActive && (
              <button type="button" disabled={busy} onClick={() => handleActivate(draft.id)} className="btn btn-primary btn-sm">
                <Check className="h-3.5 w-3.5" />
                设为当前生效
              </button>
            )}
            <button type="button" disabled={busy} onClick={() => handleSaveCurrent(false)} className="btn btn-sm">
              <Save className="h-3.5 w-3.5" />
              保存修改
            </button>
            <button type="button" disabled={busy} onClick={handleCopyShareCode} className="btn btn-sm" title="复制整套 Prompt 方案的紧凑分享码">
              <Copy className="h-3.5 w-3.5" />
              分享码
            </button>
            <button type="button" disabled={busy} onClick={handleDeleteOrReset} className="btn btn-danger btn-sm">
              {draft.builtin ? <RotateCcw className="h-3.5 w-3.5" /> : <Trash2 className="h-3.5 w-3.5" />}
              {draft.builtin ? '恢复默认' : '删除'}
            </button>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <label className="field-label">方案名称</label>
            <input
              value={draft.name}
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              className="field w-full"
            />
          </div>
          <div>
            <label className="field-label">适用场景说明</label>
            <input
              value={draft.description}
              onChange={(e) => setDraft({ ...draft, description: e.target.value })}
              className="field w-full"
            />
          </div>
        </div>

        {/* 3-Stage Prompt Tabs */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="seg" role="group" aria-label="Prompt 阶段">
            <button
              type="button"
              aria-pressed={activeEditorTab === 'step4'}
              onClick={() => setActiveEditorTab('step4')}
            >
              Step 4 · 深层读心与思绪流（DeepSeek）
            </button>
            <button
              type="button"
              aria-pressed={activeEditorTab === 'step3'}
              onClick={() => setActiveEditorTab('step3')}
            >
              Step 3 · 2×3 网格视觉取证（VLM）
            </button>
            <button
              type="button"
              aria-pressed={activeEditorTab === 'track_b'}
              onClick={() => setActiveEditorTab('track_b')}
            >
              Track B · 声音与肢体锚点（Omni）
            </button>
          </div>
        </div>

        {activeEditorTab === 'step4' && (
          <div>
            <label className="field-label">
              发送给 Step 4 深度推理模型的系统提示词（直接决定“读心术”锐利度、口吻与实时思绪流风格）
            </label>
            <textarea
              rows={10}
              value={draft.step4_mind_reader_prompt}
              onChange={(e) => setDraft({ ...draft, step4_mind_reader_prompt: e.target.value })}
              className="field w-full resize-y leading-relaxed"
            />
          </div>
        )}

        {activeEditorTab === 'step3' && (
          <div>
            <label className="field-label">
              发送给 Step 3 云端视觉法医模型的指令（围绕 2×3 高清网格图做客观 FACS 时序演变核验）
            </label>
            <textarea
              rows={8}
              value={draft.step3_forensic_prompt}
              onChange={(e) => setDraft({ ...draft, step3_forensic_prompt: e.target.value })}
              className="field w-full resize-y leading-relaxed"
            />
          </div>
        )}

        {activeEditorTab === 'track_b' && (
          <div>
            <label className="field-label">
              发送给 Track B（Qwen3.8-Omni-Flash）的副语言异常与肢体微动作提取准则
            </label>
            <textarea
              rows={7}
              value={draft.track_b_prompt}
              onChange={(e) => setDraft({ ...draft, track_b_prompt: e.target.value })}
              className="field w-full resize-y leading-relaxed"
            />
          </div>
        )}
      </div>
    </div>
  )
}
