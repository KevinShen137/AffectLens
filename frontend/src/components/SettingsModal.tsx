import React, { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Edit3,
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Power,
  RefreshCw,
  Trash2,
  XCircle,
} from 'lucide-react'
import type {
  ASRProvider,
  ColabGPUTier,
  ColabStatus,
  ComputeTarget,
  EmotionModelName,
  LLMProvider,
  NeuralAUModel,
  SettingsResponse,
  VisionVerifyMode,
} from '../types/analysis'
import {
  type SecretProviderKey,
  fetchColabStatus,
  fetchGeminiModels,
  revealApiKey,
  saveSettings,
  stopAllColabGpus,
  testProvider,
} from '../api/client'
import {
  ASR_PROVIDER_LABELS,
  PROVIDER_LABELS,
  VISION_VERIFY_LABELS,
  formatVisionVerifyLabel,
} from '../utils/format'
import { Modal } from './Modal'
import { PromptProfilesPanel } from './PromptProfilesPanel'

type Section = 'pipeline' | 'prompts' | 'colab' | 'live' | 'keys' | 'local'

const SECTIONS: { id: Section; label: string; hint: string }[] = [
  { id: 'pipeline', label: '视频分析', hint: '方案、双路与切片' },
  { id: 'prompts', label: 'Prompt 方案', hint: '读心模板与自定义库' },
  { id: 'colab', label: '云端 GPU', hint: 'Colab 与云盘归档' },
  { id: 'live', label: '实时摄像头', hint: '独立的低延迟引擎' },
  { id: 'keys', label: '平台密钥', hint: 'API Key 与模型' },
  { id: 'local', label: '本机', hint: '声纹、情绪与就绪状态' },
]

interface Props {
  open: boolean
  settingsData: SettingsResponse | null
  onClose: () => void
  onUpdated: (data: SettingsResponse) => void
}

interface ModelOption {
  id: string
  label: string
  tier?: string
}

const DEFAULT_GEMINI_MODELS: ModelOption[] = [
  { id: 'gemini-3.6-flash', label: 'gemini-3.6-flash · 推荐主力（免费层稳快、图文强）' },
  { id: 'gemini-4-hydrogen', label: 'gemini-4-hydrogen · 新一代深度推理（免费层）' },
  { id: 'gemini-helium', label: 'gemini-helium · 新一代均衡推理（免费层）' },
  { id: 'gemini-3.8-flash', label: 'gemini-3.8-flash · 最新 3.x（高峰偶发 503）' },
  { id: 'gemini-3.5-flash', label: 'gemini-3.5-flash · 稳定多模态备选' },
  { id: 'gemini-4-neon', label: 'gemini-4-neon · 旗舰推理（付费额度）' },
  { id: 'gemini-4-carbon', label: 'gemini-4-carbon · 高阶多模态（付费额度）' },
]

const DASHSCOPE_MODELS: ModelOption[] = [
  { id: 'qwen4-max', label: 'qwen4-max · 2026 通义旗舰原生多模态（推荐）' },
  { id: 'qwen3-vl-235b-a22b-thinking', label: 'qwen3-vl-235b-a22b-thinking · 235B 深度视觉思考' },
  { id: 'qwen3-vl-235b-a22b-instruct', label: 'qwen3-vl-235b-a22b-instruct · 235B 快速视觉理解' },
  { id: 'qwen3-vl-plus', label: 'qwen3-vl-plus · 高性价比视觉理解' },
  { id: 'qwen-vl-max', label: 'qwen-vl-max · 经典视觉旗舰兼容 ID' },
]

const DASHSCOPE_ASR_MODELS: ModelOption[] = [
  { id: 'qwen3.8-omni-flash', label: 'qwen3.8-omni-flash · 2026 全模态语音转写+情绪分离（推荐）' },
  { id: 'qwen-audio-3.1-asr-flash', label: 'qwen-audio-3.1-asr-flash · 新一代高速中文 ASR' },
  { id: 'qwen-audio-turbo-latest', label: 'qwen-audio-turbo-latest · 经典音频理解备选' },
]

const DOUBAO_MODELS: ModelOption[] = [
  { id: 'doubao-seed-2.1-pro', label: 'doubao-seed-2.1-pro · 2026 豆包全模态旗舰（推荐 · 或填 ep-接入点）' },
  { id: 'doubao-seed-2.0-lite', label: 'doubao-seed-2.0-lite · 豆包 2.0 极速多模态' },
  { id: 'doubao-1-5-thinking-vision-pro-250428', label: 'doubao-1-5-thinking-vision-pro · 豆包 1.5 深度视觉思考' },
  { id: 'doubao-1-5-vision-pro-32k-250115', label: 'doubao-1-5-vision-pro-32k · 经典豆包视觉版' },
]

const ZHIPU_MODELS: ModelOption[] = [
  { id: 'glm-5.4', label: 'glm-5.4 · 2026 智谱旗舰原生多模态（推荐）' },
  { id: 'glm-5.3-flash', label: 'glm-5.3-flash · 普惠高速原生多模态' },
  { id: 'glm-4.6v', label: 'glm-4.6v · 智谱视觉推理版' },
  { id: 'glm-4v-plus-0111', label: 'glm-4v-plus-0111 · 经典视觉版' },
]

const DEEPSEEK_MODELS: ModelOption[] = [
  { id: 'deepseek-v4-pro', label: 'deepseek-v4-pro · 2026 DeepSeek V4 旗舰推理（百炼 & 官方通用 · 推荐）' },
  { id: 'deepseek-v4.1-flash', label: 'deepseek-v4.1-flash · 2026 百炼高速多模态版（百万上下文+支持看图）' },
  { id: 'deepseek-v4-flash-0731', label: 'deepseek-v4-flash-0731 · 百炼极速高性价比版' },
  { id: 'deepseek-flash', label: 'deepseek-flash · DeepSeek 官方别名（走百炼时自动映射 v4.1-flash）' },
  { id: 'deepseek-reasoner', label: 'deepseek-reasoner · 历史兼容推理路由' },
]

const CLOUD_TABS: { id: SecretProviderKey; llmId: LLMProvider; label: string; tag: string }[] = [
  { id: 'dashscope', llmId: 'dashscope', label: '阿里云百炼', tag: '语音' },
  { id: 'doubao', llmId: 'doubao', label: '字节豆包', tag: '微表情' },
  { id: 'deepseek', llmId: 'deepseek', label: 'DeepSeek', tag: '推理' },
  { id: 'zhipu', llmId: 'zhipu', label: '智谱清言', tag: 'GLM-5.4' },
  { id: 'gemini', llmId: 'gemini', label: 'Google Gemini', tag: '海外全能' },
  { id: 'openai', llmId: 'openai_compatible', label: 'OpenAI / 兼容', tag: '自定义' },
]

interface ApiKeyFieldProps {
  title: string
  providerKey: SecretProviderKey
  isSet: boolean
  masked: string
  draftValue: string
  editing: boolean
  onDraftChange: (v: string) => void
  onStartEdit: () => void
  onCancelEdit: () => void
  onClearSaved: () => Promise<void>
  placeholder: string
}

const ApiKeyField: React.FC<ApiKeyFieldProps> = ({
  title,
  providerKey,
  isSet,
  masked,
  draftValue,
  editing,
  onDraftChange,
  onStartEdit,
  onCancelEdit,
  onClearSaved,
  placeholder,
}) => {
  const [revealedSaved, setRevealedSaved] = useState<string | null>(null)
  const [loadingReveal, setLoadingReveal] = useState(false)
  const [showDraftPlain, setShowDraftPlain] = useState(true)
  const [clearing, setClearing] = useState(false)

  useEffect(() => {
    setRevealedSaved(null)
  }, [isSet, masked, editing, providerKey])

  const handleToggleRevealSaved = async () => {
    if (revealedSaved !== null) {
      setRevealedSaved(null)
      return
    }
    setLoadingReveal(true)
    try {
      const res = await revealApiKey(providerKey)
      setRevealedSaved(res.api_key || '')
    } finally {
      setLoadingReveal(false)
    }
  }

  const handleClear = async () => {
    setClearing(true)
    try {
      await onClearSaved()
      setRevealedSaved(null)
    } finally {
      setClearing(false)
    }
  }

  if (isSet && !editing) {
    return (
      <div>
        <div className="mb-1 flex items-center justify-between text-xs">
          <span className="flex items-center gap-1.5 text-ink-2">
            <KeyRound className="h-3.5 w-3.5 text-ok" />
            {title}
          </span>
          <span className="rounded-ctl bg-ok/15 px-1.5 py-0 text-2xs text-ok">
            已保存生效
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 rounded-ctl border border-line-2 bg-well px-3 py-2">
          <code className="num min-w-0 flex-1 break-all text-xs text-ink-2">
            {revealedSaved !== null ? revealedSaved : masked}
          </code>
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={handleToggleRevealSaved}
              disabled={loadingReveal}
              className="btn btn-sm"
            >
              {loadingReveal ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : revealedSaved !== null ? (
                <EyeOff className="h-3 w-3" />
              ) : (
                <Eye className="h-3 w-3" />
              )}
              {revealedSaved !== null ? '隐藏' : '查看完整'}
            </button>
            <button
              type="button"
              onClick={onStartEdit}
              className="btn btn-sm"
            >
              <Edit3 className="h-3 w-3" />
              更换
            </button>
            <button
              type="button"
              onClick={handleClear}
              disabled={clearing}
              className="btn btn-danger btn-sm"
            >
              <Trash2 className="h-3 w-3" />
              清空
            </button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="text-ink-2">
          {title} {!isSet && <span className="text-warn">（未配置）</span>}
        </span>
        {isSet && editing && (
          <button
            type="button"
            onClick={onCancelEdit}
            className="text-2xs text-dim hover:text-ink"
          >
            取消更换（保留 {masked}）
          </button>
        )}
      </div>
      <div className="flex items-center gap-1.5">
        <input
          type={showDraftPlain ? 'text' : 'password'}
          value={draftValue}
          onChange={(e) => onDraftChange(e.target.value)}
          placeholder={placeholder}
          className="field num min-w-0 flex-1"
        />
        <button
          type="button"
          onClick={() => setShowDraftPlain((v) => !v)}
          className="btn"
          title="切换明文/密文"
        >
          {showDraftPlain ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
        </button>
      </div>
    </div>
  )
}

/** Hybrid dropdown + free text model picker so user can pick 2026 presets OR type any custom ID / ep-endpoint */
const ModelComboInput: React.FC<{
  label: string
  value: string
  options: ModelOption[]
  onChange: (v: string) => void
  placeholder?: string
}> = ({ label, value, options, onChange, placeholder }) => {
  const isPreset = options.some((o) => o.id === value)
  return (
    <div>
      <label className="mb-1 block text-xs text-dim">{label}</label>
      <select
        value={isPreset ? value : '__custom__'}
        onChange={(e) => {
          if (e.target.value !== '__custom__') onChange(e.target.value)
        }}
        className="field w-full"
      >
        {options.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label}
          </option>
        ))}
        <option value="__custom__">自定义模型 ID / 推理接入点（下方输入）</option>
      </select>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder || '可直接修改或粘贴官方 Model ID / ep-接入点 ID'}
        className="field num mt-1.5 w-full"
      />
    </div>
  )
}

export const SettingsModal: React.FC<Props> = ({
  open,
  settingsData,
  onClose,
  onUpdated,
}) => {
  const s = settingsData?.settings
  const cap = settingsData?.local_capabilities

  const [asrProvider, setAsrProvider] = useState<ASRProvider>(s?.asr_provider || 'dashscope')
  const [visionVerifyMode, setVisionVerifyMode] = useState<VisionVerifyMode>(
    s?.vision_verify_mode || 'doubao',
  )
  const [provider, setProvider] = useState<LLMProvider>(s?.llm_provider || 'deepseek')
  const [activeCloudTab, setActiveCloudTab] = useState<SecretProviderKey>('dashscope')

  const [draftKeys, setDraftKeys] = useState<Record<SecretProviderKey, string>>({
    gemini: '',
    dashscope: '',
    doubao: '',
    zhipu: '',
    deepseek: '',
    openai: '',
  })
  const [editingKey, setEditingKey] = useState<Record<SecretProviderKey, boolean>>({
    gemini: false,
    dashscope: false,
    doubao: false,
    zhipu: false,
    deepseek: false,
    openai: false,
  })

  const [geminiModel, setGeminiModel] = useState(s?.gemini_model || 'gemini-3.6-flash')
  const [geminiModels, setGeminiModels] = useState<ModelOption[]>(DEFAULT_GEMINI_MODELS)
  const [loadingModels, setLoadingModels] = useState(false)

  const [dashscopeModel, setDashscopeModel] = useState(s?.dashscope_model || 'qwen4-max')
  const [dashscopeAsrModel, setDashscopeAsrModel] = useState(
    s?.dashscope_asr_model || 'qwen3.8-omni-flash',
  )
  const [dashscopeBaseUrl, setDashscopeBaseUrl] = useState(
    s?.dashscope_base_url || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  )

  const [doubaoModel, setDoubaoModel] = useState(s?.doubao_model || 'doubao-seed-2.1-pro')
  const [doubaoBaseUrl, setDoubaoBaseUrl] = useState(
    s?.doubao_base_url || 'https://ark.cn-beijing.volces.com/api/v3',
  )

  const [zhipuModel, setZhipuModel] = useState(s?.zhipu_model || 'glm-5.4')
  const [zhipuBaseUrl, setZhipuBaseUrl] = useState(
    s?.zhipu_base_url || 'https://open.bigmodel.cn/api/paas/v4',
  )

  const [deepseekModel, setDeepseekModel] = useState(s?.deepseek_model || 'deepseek-v4-pro')
  const [deepseekBaseUrl, setDeepseekBaseUrl] = useState(
    s?.deepseek_base_url || 'https://api.deepseek.com/v1',
  )

  const [openaiBaseUrl, setOpenaiBaseUrl] = useState(
    s?.openai_base_url || 'https://api.openai.com/v1',
  )
  const [openaiModel, setOpenaiModel] = useState(s?.openai_model || 'gpt-4o')
  const [openaiAsrModel, setOpenaiAsrModel] = useState(s?.openai_asr_model || 'whisper-1')

  const [ollamaUrl, setOllamaUrl] = useState(s?.ollama_base_url || 'http://127.0.0.1:11434')
  const [ollamaModel, setOllamaModel] = useState(s?.ollama_model || 'qwen2.5vl:7b')
  const [analysisFps, setAnalysisFps] = useState(s?.analysis_fps || 15)
  const [enableFunasr, setEnableFunasr] = useState(s?.enable_funasr_ser ?? true)
  const [enableVoiceprint, setEnableVoiceprint] = useState(
    s?.enable_voiceprint_diarization ?? true,
  )

  // Decoupled Live Webcam Settings
  const [liveAsrProvider, setLiveAsrProvider] = useState<ASRProvider>(
    s?.live_asr_provider || 'local',
  )
  const [liveLlmProvider, setLiveLlmProvider] = useState<LLMProvider>(
    s?.live_llm_provider || 'heuristic',
  )
  const [liveFps, setLiveFps] = useState(s?.live_fps || 10)

  // Google Colab Pro GPU & Google Drive Cloud Backup Settings
  const [computeTarget, setComputeTarget] = useState<ComputeTarget>(s?.compute_target || 'local')
  const [colabGpuTier, setColabGpuTier] = useState<ColabGPUTier>(s?.colab_gpu_tier || 'A100')
  const [colabHighMem, setColabHighMem] = useState(s?.colab_high_mem ?? true)
  const [colabVlmModel, setColabVlmModel] = useState(s?.colab_vlm_model || 'auto')
  const [colabKeepAliveMode, setColabKeepAliveMode] = useState(s?.colab_keep_alive_mode ?? true)
  const [colabFallbackToLocal, setColabFallbackToLocal] = useState(
    s?.colab_fallback_to_local ?? true,
  )
  const [colabIdleTimeoutMinutes, setColabIdleTimeoutMinutes] = useState(
    s?.colab_idle_timeout_minutes ?? 30,
  )
  const [gdriveAutoBackup, setGdriveAutoBackup] = useState(s?.gdrive_auto_backup ?? true)
  const [gdriveIncludeVideo, setGdriveIncludeVideo] = useState(
    s?.gdrive_backup_include_video ?? false,
  )
  const [gdriveBackupDir, setGdriveBackupDir] = useState(s?.gdrive_backup_dir || '')

  // A/B Dual-Track & Forensic Grid Settings
  const [trackBVideoEnabled, setTrackBVideoEnabled] = useState(s?.track_b_video_enabled ?? true)
  const [trackBVideoFps, setTrackBVideoFps] = useState(s?.track_b_video_fps ?? 0.5)
  const [forensicMergeGapSec, setForensicMergeGapSec] = useState(s?.forensic_merge_gap_sec ?? 1.5)
  const [forensicMaxPerMin, setForensicMaxPerMin] = useState(s?.forensic_max_events_per_min ?? 7)
  const [forensicGridFrames, setForensicGridFrames] = useState<6 | 8>(s?.forensic_grid_frames ?? 6)
  const [forensicConcurrency, setForensicConcurrency] = useState(s?.forensic_concurrency ?? 6)
  const [debugSaveArtifacts, setDebugSaveArtifacts] = useState(s?.debug_save_artifacts ?? false)
  // Neural FACS AU (41-AU OpenGraphAU) + Upgraded EmotiEffLib + SMIRK 3D + 478-Point Dense Mesh
  const [neuralAuModel, setNeuralAuModel] = useState<NeuralAUModel>(s?.neural_au_model || 'swin_tiny_stage2')
  const [emotionModel, setEmotionModel] = useState<EmotionModelName>(s?.emotion_model || 'enet_b2_hybrid')
  const [enableSmirk3d, setEnableSmirk3d] = useState(s?.enable_smirk_3d ?? false)
  const [colabUltimateVision, setColabUltimateVision] = useState(s?.colab_ultimate_vision ?? true)
  const [saveDenseFaceMesh, setSaveDenseFaceMesh] = useState(s?.save_dense_face_mesh ?? true)
  const [colabStatus, setColabStatus] = useState<ColabStatus | null>(null)
  const [loadingColab, setLoadingColab] = useState(false)
  const [stoppingColab, setStoppingColab] = useState(false)

  const [section, setSection] = useState<Section>('pipeline')
  const [saving, setSaving] = useState(false)
  const [testingTab, setTestingTab] = useState<string | null>(null)
  const [testResult, setTestResult] = useState<{ ok: boolean; message: string } | null>(null)

  const refreshColabStatus = async () => {
    setLoadingColab(true)
    try {
      const st = await fetchColabStatus()
      setColabStatus(st)
    } catch {
      // ignore
    } finally {
      setLoadingColab(false)
    }
  }

  const handleStopAllColab = async () => {
    setStoppingColab(true)
    try {
      const res = await stopAllColabGpus()
      setTestResult({ ok: res.ok, message: `Colab GPU 释放结果：${res.message}` })
      refreshColabStatus()
    } catch (e) {
      setTestResult({ ok: false, message: e instanceof Error ? e.message : '释放失败' })
    } finally {
      setStoppingColab(false)
    }
  }

  const loadLiveGeminiModels = async () => {
    setLoadingModels(true)
    try {
      const res = await fetchGeminiModels()
      if (res.models?.length) setGeminiModels(res.models)
    } catch {
      // keep default list
    } finally {
      setLoadingModels(false)
    }
  }

  useEffect(() => {
    if (!s || !open) return
    setAsrProvider(s.asr_provider || 'local')
    setVisionVerifyMode(s.vision_verify_mode || 'local')
    setProvider(s.llm_provider)

    const tabMatch = CLOUD_TABS.find((t) => t.llmId === s.llm_provider)
    if (tabMatch) setActiveCloudTab(tabMatch.id)

    setGeminiModel(s.gemini_model || 'gemini-3.6-flash')
    setDashscopeModel(s.dashscope_model || 'qwen4-max')
    setDashscopeAsrModel(s.dashscope_asr_model || 'qwen3.8-omni-flash')
    setDashscopeBaseUrl(s.dashscope_base_url)
    setDoubaoModel(s.doubao_model || 'doubao-seed-2.1-pro')
    setDoubaoBaseUrl(s.doubao_base_url)
    setZhipuModel(s.zhipu_model || 'glm-5.4')
    setZhipuBaseUrl(s.zhipu_base_url)
    setDeepseekModel(s.deepseek_model || 'deepseek-v4-pro')
    setDeepseekBaseUrl(s.deepseek_base_url)
    setOpenaiBaseUrl(s.openai_base_url)
    setOpenaiModel(s.openai_model || 'gpt-4o')
    setOpenaiAsrModel(s.openai_asr_model || 'whisper-1')
    setOllamaUrl(s.ollama_base_url)
    setOllamaModel(s.ollama_model)
    setAnalysisFps(s.analysis_fps)
    setEnableFunasr(s.enable_funasr_ser)
    setEnableVoiceprint(s.enable_voiceprint_diarization ?? true)
    setLiveAsrProvider(s.live_asr_provider || 'local')
    setLiveLlmProvider(s.live_llm_provider || 'heuristic')
    setLiveFps(s.live_fps || 10)
    setComputeTarget(s.compute_target || 'local')
    setColabGpuTier(s.colab_gpu_tier || 'A100')
    setColabHighMem(s.colab_high_mem ?? true)
    setColabVlmModel(s.colab_vlm_model || 'auto')
    setColabKeepAliveMode(s.colab_keep_alive_mode ?? true)
    setColabFallbackToLocal(s.colab_fallback_to_local ?? true)
    setColabIdleTimeoutMinutes(s.colab_idle_timeout_minutes ?? 30)
    setGdriveAutoBackup(s.gdrive_auto_backup ?? true)
    setGdriveIncludeVideo(s.gdrive_backup_include_video ?? false)
    setGdriveBackupDir(s.gdrive_backup_dir || '')
    setTrackBVideoEnabled(s.track_b_video_enabled ?? true)
    setTrackBVideoFps(s.track_b_video_fps ?? 0.5)
    setForensicMergeGapSec(s.forensic_merge_gap_sec ?? 1.5)
    setForensicMaxPerMin(s.forensic_max_events_per_min ?? 7)
    setForensicGridFrames(s.forensic_grid_frames ?? 6)
    setForensicConcurrency(s.forensic_concurrency ?? 6)
    setDebugSaveArtifacts(s.debug_save_artifacts ?? false)
    setNeuralAuModel(s.neural_au_model || 'swin_tiny_stage2')
    setEmotionModel(s.emotion_model || 'enet_b2_hybrid')
    setEnableSmirk3d(s.enable_smirk_3d ?? false)
    setColabUltimateVision(s.colab_ultimate_vision ?? true)
    setSaveDenseFaceMesh(s.save_dense_face_mesh ?? true)
    setDraftKeys({ gemini: '', dashscope: '', doubao: '', zhipu: '', deepseek: '', openai: '' })
    setEditingKey({
      gemini: false,
      dashscope: false,
      doubao: false,
      zhipu: false,
      deepseek: false,
      openai: false,
    })
    setTestResult(null)
    if (s.gemini_api_key_set) loadLiveGeminiModels()
    refreshColabStatus()
  }, [s, open])

  if (!open) return null

  const keySetMap: Record<SecretProviderKey, boolean> = {
    gemini: Boolean(s?.gemini_api_key_set),
    dashscope: Boolean(s?.dashscope_api_key_set),
    doubao: Boolean(s?.doubao_api_key_set),
    zhipu: Boolean(s?.zhipu_api_key_set),
    deepseek: Boolean(s?.deepseek_api_key_set),
    openai: Boolean(s?.openai_api_key_set),
  }
  const maskedMap: Record<SecretProviderKey, string> = {
    gemini: s?.gemini_api_key_masked || '',
    dashscope: s?.dashscope_api_key_masked || '',
    doubao: s?.doubao_api_key_masked || '',
    zhipu: s?.zhipu_api_key_masked || '',
    deepseek: s?.deepseek_api_key_masked || '',
    openai: s?.openai_api_key_masked || '',
  }

  const deepseekViaBailian = deepseekBaseUrl.toLowerCase().includes('dashscope')
  const zhipuViaBailian = zhipuBaseUrl.toLowerCase().includes('dashscope')
  const doubaoViaBailian = doubaoBaseUrl.toLowerCase().includes('dashscope')

  const effectiveKeyReady: Record<SecretProviderKey, boolean> = {
    gemini: keySetMap.gemini,
    dashscope: keySetMap.dashscope,
    doubao: doubaoViaBailian ? keySetMap.dashscope : keySetMap.doubao,
    zhipu: zhipuViaBailian ? keySetMap.dashscope || keySetMap.zhipu : keySetMap.zhipu,
    deepseek: deepseekViaBailian ? keySetMap.dashscope || keySetMap.deepseek : keySetMap.deepseek,
    openai: keySetMap.openai,
  }

  const applyPreset = (
    preset: 'colab_pro' | 'cloud_flagship' | 'hybrid' | 'all_local',
  ) => {
    const bailianUrl = dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    if (preset === 'colab_pro') {
      setComputeTarget('colab')
      setColabGpuTier('A100')
      setColabHighMem(true)
      setColabVlmModel('auto')
      setColabKeepAliveMode(true)
      setColabFallbackToLocal(true)
      setColabIdleTimeoutMinutes(30)
      setGdriveAutoBackup(true)
      setAnalysisFps(25)
      setTestResult({
        ok: true,
        message:
          '已选 Colab GPU：优先申请 A100，缺货转本机。用完请手动释放，闲置 30 分钟或关闭网页也会自动释放。保存后生效。',
      })
    } else if (preset === 'cloud_flagship') {
      setComputeTarget('local')
      setAsrProvider('dashscope')
      setDashscopeAsrModel('qwen3.8-omni-flash')
      const hasIndependentDoubao = keySetMap.doubao && !doubaoViaBailian && !maskedMap.doubao.startsWith('sk-ws-')
      if (hasIndependentDoubao) {
        setVisionVerifyMode('doubao')
        setDoubaoModel('doubao-seed-2.1-pro')
      } else {
        setVisionVerifyMode('dashscope')
        setDashscopeModel('qwen4-max')
      }
      setProvider('deepseek')
      setDeepseekModel('deepseek-v4-pro')
      if (keySetMap.dashscope && !keySetMap.deepseek) {
        setDeepseekBaseUrl(bailianUrl)
      } else if (keySetMap.dashscope && maskedMap.deepseek.startsWith('sk-ws-')) {
        setDeepseekBaseUrl(bailianUrl)
      }
      setActiveCloudTab('dashscope')
      setTestResult({
        ok: true,
        message: hasIndependentDoubao
          ? '已选全云端旗舰：百炼语音 + 豆包视觉 + DeepSeek V4 推理。各平台可在「平台密钥」独立切换官方或百炼通道。'
          : '已选全云端旗舰（百炼一 Key 通吃）：qwen3.8-omni-flash 语音 + qwen4-max 视觉 + 百炼 deepseek-v4-pro 推理。保存后生效。',
      })
    } else if (preset === 'hybrid') {
      setComputeTarget('local')
      setAsrProvider('local')
      setVisionVerifyMode('local')
      setProvider(effectiveKeyReady.deepseek ? 'deepseek' : effectiveKeyReady.dashscope ? 'dashscope' : 'gemini')
      setTestResult({
        ok: true,
        message: '已选本地加云推理：本机 Whisper 与声纹、本机视觉、云端推理。保存后生效。',
      })
    } else {
      setComputeTarget('local')
      setAsrProvider('local')
      setVisionVerifyMode('local')
      setProvider(cap?.mlx_vlm_installed ? 'mlx' : cap?.ollama_reachable ? 'ollama' : 'heuristic')
      setTestResult({
        ok: true,
        message: '已选纯本地：全程离线，没有 API 费用。保存后生效。',
      })
    }
  }

  const applySavedResponse = (res: SettingsResponse) => {
    onUpdated({
      settings: res.settings,
      models_status: settingsData?.models_status || {},
      models_ready: settingsData?.models_ready ?? true,
      local_capabilities: res.local_capabilities ?? settingsData?.local_capabilities,
    })
  }

  const handleSave = async () => {
    setSaving(true)
    setTestResult(null)
    try {
      const patch: Record<string, unknown> = {
        asr_provider: asrProvider,
        vision_verify_mode: visionVerifyMode,
        llm_provider: provider,
        gemini_model: geminiModel.trim() || 'gemini-3.6-flash',
        dashscope_base_url: dashscopeBaseUrl.trim(),
        dashscope_model: dashscopeModel.trim() || 'qwen4-max',
        dashscope_asr_model: dashscopeAsrModel.trim() || 'qwen3.8-omni-flash',
        doubao_base_url: doubaoBaseUrl.trim(),
        doubao_model: doubaoModel.trim() || 'doubao-seed-2.1-pro',
        zhipu_base_url: zhipuBaseUrl.trim(),
        zhipu_model: zhipuModel.trim() || 'glm-5.4',
        deepseek_base_url: deepseekBaseUrl.trim(),
        deepseek_model: deepseekModel.trim() || 'deepseek-v4-pro',
        openai_base_url: openaiBaseUrl.trim(),
        openai_model: openaiModel.trim() || 'gpt-4o',
        openai_asr_model: openaiAsrModel.trim() || 'whisper-1',
        ollama_base_url: ollamaUrl.trim(),
        ollama_model: ollamaModel.trim() || 'qwen2.5vl:7b',
        mlx_model: 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit',
        whisper_model: 'large-v3-turbo',
        analysis_fps: analysisFps,
        enable_funasr_ser: enableFunasr,
        enable_voiceprint_diarization: enableVoiceprint,
        live_asr_provider: liveAsrProvider,
        live_llm_provider: liveLlmProvider,
        live_fps: liveFps,
        compute_target: computeTarget,
        colab_gpu_tier: colabGpuTier,
        colab_high_mem: colabHighMem,
        colab_vlm_model: colabVlmModel,
        colab_auto_stop: !colabKeepAliveMode,
        colab_keep_alive_mode: colabKeepAliveMode,
        colab_fallback_to_local: colabFallbackToLocal,
        colab_idle_timeout_minutes: colabIdleTimeoutMinutes,
        gdrive_auto_backup: gdriveAutoBackup,
        gdrive_backup_include_video: gdriveIncludeVideo,
        gdrive_backup_dir: gdriveBackupDir.trim(),
        track_b_video_enabled: trackBVideoEnabled,
        track_b_video_fps: trackBVideoFps,
        forensic_merge_gap_sec: forensicMergeGapSec,
        forensic_max_events_per_min: forensicMaxPerMin,
        forensic_grid_frames: forensicGridFrames,
        forensic_concurrency: forensicConcurrency,
        debug_save_artifacts: debugSaveArtifacts,
        neural_au_model: neuralAuModel,
        emotion_model: emotionModel,
        enable_smirk_3d: enableSmirk3d,
        colab_ultimate_vision: colabUltimateVision,
        save_dense_face_mesh: saveDenseFaceMesh,
      }
      if (draftKeys.gemini.trim()) patch.gemini_api_key = draftKeys.gemini.trim()
      if (draftKeys.dashscope.trim()) patch.dashscope_api_key = draftKeys.dashscope.trim()
      if (draftKeys.doubao.trim()) patch.doubao_api_key = draftKeys.doubao.trim()
      if (draftKeys.zhipu.trim()) patch.zhipu_api_key = draftKeys.zhipu.trim()
      if (draftKeys.deepseek.trim()) patch.deepseek_api_key = draftKeys.deepseek.trim()
      if (draftKeys.openai.trim()) patch.openai_api_key = draftKeys.openai.trim()

      const res = await saveSettings(patch)
      applySavedResponse(res)
      setDraftKeys({ gemini: '', dashscope: '', doubao: '', zhipu: '', deepseek: '', openai: '' })
      setEditingKey({
        gemini: false,
        dashscope: false,
        doubao: false,
        zhipu: false,
        deepseek: false,
        openai: false,
      })
      setTestResult({ ok: true, message: '配置已保存并立即生效' })
      if (res.settings.gemini_api_key_set) loadLiveGeminiModels()
    } catch (err) {
      setTestResult({ ok: false, message: err instanceof Error ? err.message : '保存失败' })
    } finally {
      setSaving(false)
    }
  }

  const handleClearKey = async (which: SecretProviderKey) => {
    const res = await saveSettings({ [`${which}_api_key`]: '__CLEAR__' })
    applySavedResponse(res)
    setTestResult({ ok: true, message: `已清空 ${which} API Key` })
  }

  const handleTestSpecific = async (target: LLMProvider) => {
    await handleSave()
    setTestingTab(target)
    try {
      const res = await testProvider(target)
      setTestResult({ ok: res.ok, message: `[${target}] ${res.message}` })
    } catch (err) {
      setTestResult({ ok: false, message: err instanceof Error ? err.message : '测试失败' })
    } finally {
      setTestingTab(null)
    }
  }

  // Required keys checklist for currently selected 3-stage pipeline
  const requiredStages: { stage: string; tab: SecretProviderKey; label: string; ok: boolean }[] = []
  if (asrProvider === 'dashscope') {
    requiredStages.push({ stage: '阶段1 语音', tab: 'dashscope', label: `百炼 ${dashscopeAsrModel}`, ok: effectiveKeyReady.dashscope })
  } else if (asrProvider === 'gemini') {
    requiredStages.push({ stage: '阶段1 语音', tab: 'gemini', label: 'Gemini', ok: effectiveKeyReady.gemini })
  } else if (asrProvider === 'openai_compatible') {
    requiredStages.push({ stage: '阶段1 语音', tab: 'openai', label: 'OpenAI兼容', ok: effectiveKeyReady.openai })
  }
  if (visionVerifyMode === 'doubao') {
    requiredStages.push({
      stage: '阶段2 视觉',
      tab: 'doubao',
      label: doubaoViaBailian ? '豆包（百炼未托管，将改用百炼）' : `豆包 ${doubaoModel}`,
      ok: effectiveKeyReady.doubao,
    })
  } else if (visionVerifyMode === 'dashscope') {
    requiredStages.push({ stage: '阶段2 视觉', tab: 'dashscope', label: `百炼 ${dashscopeModel}`, ok: effectiveKeyReady.dashscope })
  } else if (visionVerifyMode === 'zhipu') {
    requiredStages.push({
      stage: '阶段2 视觉',
      tab: 'zhipu',
      label: zhipuViaBailian ? `智谱 ${zhipuModel} (百炼)` : `智谱 ${zhipuModel}`,
      ok: effectiveKeyReady.zhipu,
    })
  } else if (visionVerifyMode === 'gemini') {
    requiredStages.push({ stage: '阶段2 视觉', tab: 'gemini', label: 'Gemini', ok: effectiveKeyReady.gemini })
  }
  const stage3Map: Partial<Record<LLMProvider, { tab: SecretProviderKey; label: string }>> = {
    deepseek: { tab: 'deepseek', label: deepseekViaBailian ? `DeepSeek ${deepseekModel} (百炼)` : `DeepSeek ${deepseekModel}` },
    dashscope: { tab: 'dashscope', label: `百炼 ${dashscopeModel}` },
    doubao: { tab: 'doubao', label: `豆包 ${doubaoModel}` },
    zhipu: { tab: 'zhipu', label: zhipuViaBailian ? `智谱 ${zhipuModel} (百炼)` : `智谱 ${zhipuModel}` },
    gemini: { tab: 'gemini', label: `Gemini ${geminiModel}` },
    openai_compatible: { tab: 'openai', label: `OpenAI ${openaiModel}` },
  }
  const s3Info = stage3Map[provider]
  if (s3Info) {
    requiredStages.push({
      stage: '阶段3 推理',
      tab: s3Info.tab,
      label: s3Info.label,
      ok: effectiveKeyReady[s3Info.tab],
    })
  }

  const noKeyStages = requiredStages.filter((r) => !r.ok).length

  return (
    <Modal
      title="引擎设置"
      width="h-[760px] max-w-5xl"
      onClose={onClose}
      footer={
        <>
          {testResult && (
            <p role="status" className={`mr-auto max-h-12 min-w-0 flex-1 overflow-y-auto text-xs leading-relaxed ${testResult.ok ? 'text-ok' : 'text-crit'}`}>
              {testResult.message}
            </p>
          )}
          <button type="button" disabled={testingTab !== null || saving} onClick={() => handleTestSpecific(provider)} className="btn" title="先保存，再测试第三阶段的推理引擎">
            {testingTab === provider && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            保存并测试推理引擎
          </button>
          <button type="button" disabled={saving} onClick={handleSave} className="btn btn-primary">
            {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            保存设置
          </button>
        </>
      }
    >
      <div className="grid min-h-full sm:grid-cols-[176px_1fr]">
        <nav aria-label="设置分区" className="flex overflow-x-auto border-b border-line bg-ground sm:sticky sm:top-0 sm:flex-col sm:self-stretch sm:border-r sm:border-b-0 sm:py-2">
          {SECTIONS.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-current={section === item.id ? 'page' : undefined}
              onClick={() => setSection(item.id)}
              className={`shrink-0 px-5 py-2.5 text-left transition-colors focus-visible:-outline-offset-2 ${
                section === item.id ? 'bg-panel text-ink' : 'text-dim hover:text-ink'
              }`}
            >
              <span className={`flex items-center gap-2 text-[13px] ${section === item.id ? 'font-bold' : ''}`}>
                {item.label}
                {item.id === 'keys' && noKeyStages > 0 && <span className="text-2xs font-normal text-warn">缺 {noKeyStages}</span>}
                {item.id === 'colab' && computeTarget === 'colab' && <span className="text-2xs font-normal text-bill">已启用</span>}
              </span>
              <span className="hidden text-2xs text-mute sm:block">{item.hint}</span>
            </button>
          ))}
        </nav>

        <div className="min-w-0 space-y-6 p-5">
          {section === 'pipeline' && (
            <>
          {/* One-click presets */}
          <div>
            <h3 className="mb-2 text-[13px] font-bold text-ink">套用方案</h3>
            <div className="grid gap-px overflow-hidden rounded-ctl border border-line-2 bg-line-2 sm:grid-cols-4">
              {(
                [
                  ['colab_pro', 'Colab GPU', 'A100 跑 32B，缺卡自动转本机'],
                  ['cloud_flagship', '全云端旗舰', '自动复用百炼或各自官方通道'],
                  ['hybrid', '本地加云推理', '本机提取声画，云端推理报告'],
                  ['all_local', '纯本地', '完全离线，没有 API 费用'],
                ] as const
              ).map(([id, name, note]) => (
                <button key={id} type="button" onClick={() => applyPreset(id)} className="flex flex-col justify-start bg-panel p-3 text-left transition-colors hover:bg-raised focus-visible:-outline-offset-2">
                  <span className="block text-xs font-bold text-ink">{name}</span>
                  <span className="mt-1 block text-2xs leading-relaxed text-dim">{note}</span>
                </button>
              ))}
            </div>
          </div>
          {/* 3-Stage Independent Routing */}
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13px] font-bold text-ink">分析引擎</h3>
            </div>
            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <label className="field-label">
                  1 语音转写与说话人分离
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
                  2 视觉采样与微表情精核
                </label>
                <select
                  value={visionVerifyMode}
                  onChange={(e) => setVisionVerifyMode(e.target.value as VisionVerifyMode)}
                  className="field w-full"
                >
                  {Object.keys(VISION_VERIFY_LABELS).map((k) => (
                    <option key={k} value={k}>
                      {formatVisionVerifyLabel(k, analysisFps)}
                    </option>
                  ))}
                </select>
                {visionVerifyMode === 'zhipu' && (
                  <div className="mt-1.5 flex items-center justify-between gap-2 text-2xs text-dim">
                    <span>通道</span>
                    <div className="seg" role="group" aria-label="阶段2 智谱通道">
                      <button
                        type="button"
                        aria-pressed={zhipuViaBailian}
                        onClick={() =>
                          setZhipuBaseUrl(
                            dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                          )
                        }
                      >
                        阿里云百炼
                      </button>
                      <button
                        type="button"
                        aria-pressed={!zhipuViaBailian}
                        onClick={() => setZhipuBaseUrl('https://open.bigmodel.cn/api/paas/v4')}
                      >
                        智谱官方
                      </button>
                    </div>
                  </div>
                )}
                {visionVerifyMode === 'doubao' && (
                  <div className="mt-1.5 space-y-1 text-2xs">
                    <div className="flex items-center justify-between gap-2 text-dim">
                      <span>通道</span>
                      <div className="seg" role="group" aria-label="阶段2 豆包通道">
                        <button
                          type="button"
                          aria-pressed={!doubaoViaBailian}
                          onClick={() => setDoubaoBaseUrl('https://ark.cn-beijing.volces.com/api/v3')}
                        >
                          火山方舟官方
                        </button>
                        <button
                          type="button"
                          aria-pressed={doubaoViaBailian}
                          onClick={() =>
                            setDoubaoBaseUrl(
                              dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                            )
                          }
                        >
                          阿里云百炼
                        </button>
                      </div>
                    </div>
                    {doubaoViaBailian && (
                      <p className="text-warn">百炼未托管豆包，运行时将自动改用百炼 {dashscopeModel}</p>
                    )}
                  </div>
                )}
              </div>
              <div>
                <label className="field-label">
                  3 心理与可信度推理
                </label>
                <select
                  value={provider}
                  onChange={(e) => {
                    const next = e.target.value as LLMProvider
                    setProvider(next)
                    const tabMatch = CLOUD_TABS.find((t) => t.llmId === next)
                    if (tabMatch) setActiveCloudTab(tabMatch.id)
                  }}
                  className="field w-full"
                >
                  {Object.entries(PROVIDER_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
                {provider === 'deepseek' && (
                  <div className="mt-1.5 flex items-center justify-between gap-2 text-2xs text-dim">
                    <span>通道</span>
                    <div className="seg" role="group" aria-label="阶段3 DeepSeek 通道">
                      <button
                        type="button"
                        aria-pressed={deepseekViaBailian}
                        onClick={() => {
                          setDeepseekBaseUrl(
                            dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                          )
                          if (deepseekModel === 'deepseek-flash') setDeepseekModel('deepseek-v4.1-flash')
                        }}
                      >
                        阿里云百炼
                      </button>
                      <button
                        type="button"
                        aria-pressed={!deepseekViaBailian}
                        onClick={() => setDeepseekBaseUrl('https://api.deepseek.com/v1')}
                      >
                        DeepSeek 官方
                      </button>
                    </div>
                  </div>
                )}
                {provider === 'zhipu' && (
                  <div className="mt-1.5 flex items-center justify-between gap-2 text-2xs text-dim">
                    <span>通道</span>
                    <div className="seg" role="group" aria-label="阶段3 智谱通道">
                      <button
                        type="button"
                        aria-pressed={zhipuViaBailian}
                        onClick={() =>
                          setZhipuBaseUrl(
                            dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                          )
                        }
                      >
                        阿里云百炼
                      </button>
                      <button
                        type="button"
                        aria-pressed={!zhipuViaBailian}
                        onClick={() => setZhipuBaseUrl('https://open.bigmodel.cn/api/paas/v4')}
                      >
                        智谱官方
                      </button>
                    </div>
                  </div>
                )}
                {provider === 'doubao' && (
                  <div className="mt-1.5 space-y-1 text-2xs">
                    <div className="flex items-center justify-between gap-2 text-dim">
                      <span>通道</span>
                      <div className="seg" role="group" aria-label="阶段3 豆包通道">
                        <button
                          type="button"
                          aria-pressed={!doubaoViaBailian}
                          onClick={() => setDoubaoBaseUrl('https://ark.cn-beijing.volces.com/api/v3')}
                        >
                          火山方舟官方
                        </button>
                        <button
                          type="button"
                          aria-pressed={doubaoViaBailian}
                          onClick={() =>
                            setDoubaoBaseUrl(
                              dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                            )
                          }
                        >
                          阿里云百炼
                        </button>
                      </div>
                    </div>
                    {doubaoViaBailian && (
                      <p className="text-warn">百炼未托管豆包，运行时将自动改用百炼 {dashscopeModel}</p>
                    )}
                  </div>
                )}
              </div>
            </div>

            {/* Synchronized Video Analysis Sampling FPS right inside Stage 2! */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-ink-2">采样帧率</span>
                {[
                  { v: 10, lbl: '10 极速' },
                  { v: 15, lbl: '15 均衡，推荐' },
                  { v: 25, lbl: '25 高精' },
                  { v: 30, lbl: '30 满帧' },
                ].map((opt) => (
                  <button
                    key={opt.v}
                    type="button"
                    onClick={() => setAnalysisFps(opt.v)}
                    aria-pressed={analysisFps === opt.v}
                    className="btn btn-sm"
                  >
                    {opt.lbl}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5 text-2xs text-dim">
                <span>自定义</span>
                <input
                  type="number"
                  min={5}
                  max={30}
                  value={analysisFps}
                  onChange={(e) =>
                    setAnalysisFps(Math.max(5, Math.min(30, Number(e.target.value) || 15)))
                  }
                  className="field num w-14"
                />
                <span>FPS</span>
              </div>
            </div>

            {/* Required Keys Quick Checklist */}
            {requiredStages.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 border-t border-line pt-4 text-xs">
                <span className="text-dim">需要的 Key</span>
                {requiredStages.map((item, idx) => (
                  <button
                    key={`${item.stage}-${idx}`}
                    type="button"
                    onClick={() => {
                      setActiveCloudTab(item.tab)
                      setSection('keys')
                    }}
                    className={`inline-flex items-center gap-1 rounded-ctl border px-2 py-0.5 transition ${
                      item.ok
                        ? 'border-ok/35 bg-ok/10 text-ok'
                        : 'border-warn/45 bg-warn/15 text-warn hover:bg-warn/25'
                    }`}
                  >
                    {item.ok ? (
                      <CheckCircle2 className="h-3 w-3" />
                    ) : (
                      <KeyRound className="h-3 w-3" />
                    )}
                    {item.label} {item.ok ? '已就绪' : '待填写'}
                  </button>
                ))}
              </div>
            )}

            {/* A/B Dual-Track & Forensic Grid Slicing Controls */}
            <div className="space-y-3 border-t border-line pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-xs font-bold text-ink">A/B 双路触发与 2×3 网格法医精核</h4>
                <span className="text-2xs text-mute">A 路 30fps 肌肉基线+僵直 · B 路 Omni 声音+肢体</span>
              </div>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <label className="field-label">B 路画面抽帧密度</label>
                  <select
                    value={trackBVideoFps}
                    disabled={!trackBVideoEnabled}
                    onChange={(e) => setTrackBVideoFps(Number(e.target.value))}
                    className="field w-full disabled:opacity-45"
                  >
                    <option value={0.5}>0.5 FPS（每 2 秒 1 帧 · 推荐省钱）</option>
                    <option value={1}>1.0 FPS（每秒 1 帧 · 更密肢体）</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">时序网格规格</label>
                  <select
                    value={forensicGridFrames}
                    onChange={(e) => setForensicGridFrames(Number(e.target.value) as 6 | 8)}
                    className="field w-full"
                  >
                    <option value={6}>2×3（±1s 共 6 帧 · 推荐）</option>
                    <option value={8}>2×4（±1s 共 8 帧 · 更细）</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">每分钟精核上限（控本）</label>
                  <input
                    type="number"
                    min={2}
                    max={15}
                    value={forensicMaxPerMin}
                    onChange={(e) => setForensicMaxPerMin(Math.max(2, Math.min(15, Number(e.target.value) || 7)))}
                    className="field num w-full"
                  />
                </div>
                <div>
                  <label className="field-label">Step 3 并发数 / 合并窗口(秒)</label>
                  <div className="flex gap-1.5">
                    <input
                      type="number"
                      min={1}
                      max={12}
                      value={forensicConcurrency}
                      onChange={(e) => setForensicConcurrency(Math.max(1, Math.min(12, Number(e.target.value) || 6)))}
                      title="并发数"
                      className="field num w-1/2"
                    />
                    <input
                      type="number"
                      step={0.5}
                      min={0.5}
                      max={5}
                      value={forensicMergeGapSec}
                      onChange={(e) => setForensicMergeGapSec(Math.max(0.5, Math.min(5, Number(e.target.value) || 1.5)))}
                      title="合并间隔(秒)"
                      className="field num w-1/2"
                    />
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-x-6 gap-y-1.5 text-xs text-ink-2">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={trackBVideoEnabled}
                    onChange={(e) => setTrackBVideoEnabled(e.target.checked)}
                  />
                  B 路同步传低帧率画面给 Qwen-Omni 抓摸鼻/抱臂等肢体微动作（关闭则降级纯音频）
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={debugSaveArtifacts}
                    onChange={(e) => setDebugSaveArtifacts(e.target.checked)}
                  />
                  DEBUG_SAVE_ARTIFACTS（落盘保存网格图与全部中间 JSON 到 forensic_debug/）
                </label>
              </div>
            </div>
          </div>
            </>
          )}
          {section === 'prompts' && (
            <PromptProfilesPanel
              onStatus={setTestResult}
              onActiveChanged={(pid) => {
                if (settingsData) {
                  onUpdated({
                    ...settingsData,
                    settings: { ...settingsData.settings, active_prompt_profile_id: pid },
                  })
                }
              }}
            />
          )}
          {section === 'colab' && (
            <>
          {/* Google Colab Pro GPU Full-Auto Pipeline & Google Drive Cloud Archive */}
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13px] font-bold text-ink">视频在哪里分析</h3>
              <div className="seg">
                <button
                  type="button"
                  onClick={() => setComputeTarget('local')}
                  aria-pressed={computeTarget === 'local'}
                >
                  在本机运行
                </button>
                <button
                  type="button"
                  onClick={() => setComputeTarget('colab')}
                  aria-pressed={computeTarget === 'colab'}
                >
                  使用 Colab GPU
                </button>
              </div>
            </div>

            {/* Live Colab Auth / Balance / Emergency Stop Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line bg-well px-3 py-2 text-2xs">
              <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                {colabStatus?.authenticated ? (
                  <>
                    <span className="inline-flex items-center gap-1 rounded-ctl bg-ok/15 px-2 py-0.5 text-ok">
                      <CheckCircle2 className="h-3 w-3" />
                      Colab CLI 已授权 ({colabStatus.version})
                    </span>
                    {colabStatus.usage_summary && (
                      <span className="num truncate text-ink-2">
                        {colabStatus.usage_summary.replace(/\s+/g, ' ').slice(0, 80)}
                      </span>
                    )}
                    <span className="num text-dim">
                      运行中 GPU：{colabStatus.active_sessions.length}
                    </span>
                  </>
                ) : (
                  <div className="flex flex-wrap items-center gap-2 text-warn">
                    <span>首次使用请在终端执行一次 10 秒 OAuth 授权：</span>
                    <code className="num rounded-ctl bg-panel px-2 py-0.5 text-ink">
                      {colabStatus?.login_command || 'colab usage'}
                    </code>
                  </div>
                )}
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  disabled={loadingColab}
                  onClick={refreshColabStatus}
                  className="btn btn-sm"
                >
                  <RefreshCw className={`h-3 w-3 ${loadingColab ? 'animate-spin' : ''}`} />
                  刷新额度
                </button>
                <button
                  type="button"
                  disabled={stoppingColab}
                  onClick={handleStopAllColab}
                  className="btn btn-danger btn-sm"
                  title="强制停止并释放你 Colab 账号下全部正在计费的 GPU 运行时"
                >
                  {stoppingColab ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Power className="h-3 w-3" />
                  )}
                  释放全部 GPU
                </button>
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <label className="field-label">
                  GPU 规格（不使用 T4）
                </label>
                <select
                  value={colabGpuTier}
                  onChange={(e) => setColabGpuTier(e.target.value as ColabGPUTier)}
                  className="field w-full"
                >
                  <option value="A100">A100 (40/80GB) · 推荐主力（稳跑 32B，申请不到自动转本机）</option>
                  <option value="H100">H100 (80GB) · 顶级算力（缺货试 A100，否则自动转本机）</option>
                  <option value="L4">L4 (24GB) · 单条速度约同 M3 Pro（仅建议多视频批量 8B）</option>
                </select>
              </div>

              <div>
                <label className="field-label">
                  云端多模态模型
                </label>
                <select
                  value={colabVlmModel}
                  onChange={(e) => setColabVlmModel(e.target.value)}
                  className="field w-full"
                >
                  <option value="auto">智能匹配显存（A100→32B 满血 / L4→7B BF16 · 推荐）</option>
                  <option value="Qwen/Qwen2.5-VL-32B-Instruct">Qwen2.5-VL-32B-Instruct（32B 旗舰 · 需 A100/H100）</option>
                  <option value="Qwen/Qwen2.5-VL-72B-Instruct-AWQ">Qwen2.5-VL-72B-Instruct-AWQ（72B 顶配 · 需 A100-80G/H100）</option>
                  <option value="Qwen/Qwen3-VL-8B-Instruct">Qwen3-VL-8B-Instruct（2026 新一代 8B · L4 极速）</option>
                  <option value="Qwen/Qwen2.5-VL-7B-Instruct">Qwen2.5-VL-7B-Instruct（轻量高速 · L4）</option>
                  <option value="use_stage3_api">仅 Colab 跑 25-30fps 视觉+语音 → 回传走外部 API</option>
                </select>
              </div>

              <div>
                <label className="field-label">
                  云盘归档目录（留空自动检测）
                </label>
                <input
                  value={gdriveBackupDir}
                  onChange={(e) => setGdriveBackupDir(e.target.value)}
                  placeholder={colabStatus?.gdrive_dir || '自动检测 GoogleDrive/My Drive/AffectLens_Archive'}
                  className="field num w-full"
                />
              </div>
            </div>

            <div className="space-y-3 border-t border-line pt-4 text-xs text-ink-2">
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={colabKeepAliveMode}
                    onChange={(e) => setColabKeepAliveMode(e.target.checked)}
                  />
                  跑完保持显卡暖机，方便连续上传，用完手动释放
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={colabFallbackToLocal}
                    onChange={(e) => setColabFallbackToLocal(e.target.checked)}
                  />
                  申请不到 GPU 时自动转本机或云端 API
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={colabUltimateVision}
                    onChange={(e) => setColabUltimateVision(e.target.checked)}
                  />
                  A100/H100 发烧满配视觉（OpenGraphAU Swin-Base 41-AU + SMIRK CVPR 2024 3D 表情 + EmotiEffLib B2 + 478 点网格）
                </label>
              </div>
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-0.5">
                <div className="flex items-center gap-2">
                  <span className="text-2xs text-dim">网页闲置多久自动释放</span>
                  <select
                    value={colabIdleTimeoutMinutes}
                    onChange={(e) => setColabIdleTimeoutMinutes(Number(e.target.value))}
                    className="field"
                  >
                    <option value={15}>15 分钟</option>
                    <option value={30}>30 分钟（推荐）</option>
                    <option value={60}>60 分钟</option>
                  </select>
                  <span className="text-2xs text-mute">
                    （关闭全部网页 20 秒 / 退出后端也会自动释放）
                  </span>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-line pt-3">
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={gdriveAutoBackup}
                    onChange={(e) => setGdriveAutoBackup(e.target.checked)}
                  />
                  完成后自动保存报告与微表情切片到 Google 云盘
                  {colabStatus?.gdrive_ready && (
                    <span className="rounded-ctl bg-ok/15 px-1.5 py-0 text-2xs text-ok">
                      已检测到本机云盘
                    </span>
                  )}
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={gdriveIncludeVideo}
                    onChange={(e) => setGdriveIncludeVideo(e.target.checked)}
                  />
                  云盘同时备份原视频
                </label>
              </div>
            </div>
          </div>
            </>
          )}
          {section === 'live' && (
            <>
          {/* Decoupled Live Webcam Settings */}
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13px] font-bold text-ink">摄像头引擎</h3>
              <span className="text-2xs text-dim">与视频分析互不影响，视觉固定在本机运行，约 30ms 一帧</span>
            </div>
            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <label className="field-label">摄像头实时采样帧率</label>
                <select
                  value={liveFps}
                  onChange={(e) => setLiveFps(Number(e.target.value))}
                  className="field w-full"
                >
                  <option value={5}>5 FPS · 省电/防冲突（与视频台并行推荐）</option>
                  <option value={10}>10 FPS · 实时均衡推荐</option>
                  <option value={15}>15 FPS · 高灵敏微表情捕捉</option>
                </select>
              </div>
              <div>
                <label className="field-label">实时语音 3 秒转写引擎</label>
                <select
                  value={liveAsrProvider}
                  onChange={(e) => setLiveAsrProvider(e.target.value as ASRProvider)}
                  className="field w-full"
                >
                  <option value="local">本地 Whisper（免网，约 0.8s）</option>
                  <option value="dashscope">阿里云百炼云端（不占本机 CPU）</option>
                  <option value="gemini">Google Gemini 云端（不占本机 CPU）</option>
                  <option value="openai_compatible">OpenAI 兼容云端（不占本机 CPU）</option>
                </select>
              </div>
              <div>
                <label className="field-label">实时心理洞察总结引擎</label>
                <select
                  value={liveLlmProvider}
                  onChange={(e) => setLiveLlmProvider(e.target.value as LLMProvider)}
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
          </div>
            </>
          )}
          {section === 'keys' && (
            <>
          {/* Cloud API Providers Hub */}
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13px] font-bold text-ink">平台密钥与模型</h3>
              <span className="text-2xs text-mute">绿点表示已保存 Key</span>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {CLOUD_TABS.map((tab) => {
                const isActive = activeCloudTab === tab.id
                const configured = effectiveKeyReady[tab.id]
                const viaTag =
                  (tab.id === 'deepseek' && deepseekViaBailian) ||
                  (tab.id === 'zhipu' && zhipuViaBailian) ||
                  (tab.id === 'doubao' && doubaoViaBailian)
                    ? '百炼'
                    : tab.tag
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveCloudTab(tab.id)}
                    aria-pressed={isActive}
                    className="btn"
                  >
                    <span
                      className={`h-2 w-2 rounded-full ${
                        configured ? 'bg-ok' : 'bg-line-2'
                      }`}
                    />
                    {tab.label}
                    <span className="text-2xs opacity-65">{viaTag}</span>
                  </button>
                )
              })}
            </div>

            {activeCloudTab === 'dashscope' && (
              <div className="space-y-3 pt-1">
                <ApiKeyField
                  title="阿里云百炼 DashScope API Key"
                  providerKey="dashscope"
                  isSet={keySetMap.dashscope}
                  masked={maskedMap.dashscope}
                  draftValue={draftKeys.dashscope}
                  editing={editingKey.dashscope}
                  onDraftChange={(v) => setDraftKeys((p) => ({ ...p, dashscope: v }))}
                  onStartEdit={() => setEditingKey((p) => ({ ...p, dashscope: true }))}
                  onCancelEdit={() => {
                    setEditingKey((p) => ({ ...p, dashscope: false }))
                    setDraftKeys((p) => ({ ...p, dashscope: '' }))
                  }}
                  onClearSaved={() => handleClearKey('dashscope')}
                  placeholder="粘贴百炼 API Key（sk-...）"
                />
                <div className="grid gap-3 sm:grid-cols-2">
                  <ModelComboInput
                    label="语音转写模型"
                    value={dashscopeAsrModel}
                    options={DASHSCOPE_ASR_MODELS}
                    onChange={setDashscopeAsrModel}
                  />
                  <ModelComboInput
                    label="视觉与推理模型"
                    value={dashscopeModel}
                    options={DASHSCOPE_MODELS}
                    onChange={setDashscopeModel}
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-2xs text-dim">
                  <input
                    value={dashscopeBaseUrl}
                    onChange={(e) => setDashscopeBaseUrl(e.target.value)}
                    className="field num min-w-0 flex-1"
                  />
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('dashscope')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'dashscope' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试百炼连通
                  </button>
                  <a
                    href="https://bailian.console.aliyun.com/"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 text-ink hover:underline"
                  >
                    获取 Key <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            )}

            {activeCloudTab === 'doubao' && (
              <div className="space-y-4 pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line bg-well px-3 py-2">
                  <span className="text-xs text-dim">接入通道</span>
                  <div className="seg" role="group" aria-label="豆包接入通道">
                    <button
                      type="button"
                      aria-pressed={!doubaoViaBailian}
                      onClick={() => setDoubaoBaseUrl('https://ark.cn-beijing.volces.com/api/v3')}
                    >
                      火山方舟官方
                    </button>
                    <button
                      type="button"
                      aria-pressed={doubaoViaBailian}
                      onClick={() =>
                        setDoubaoBaseUrl(
                          dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                        )
                      }
                    >
                      阿里云百炼通道
                    </button>
                  </div>
                </div>

                {doubaoViaBailian ? (
                  <div className="rounded-ctl border border-warn/40 bg-well px-3 py-2.5 text-xs leading-relaxed text-warn">
                    阿里云百炼平台（全部 197 个模型）暂未托管字节豆包；若你只用百炼 Key，建议把阶段 2 视觉改为「阿里云百炼 qwen4-max」或「智谱 glm-5.4（百炼通道）」。如保持此项，分析时也会自动改用百炼 {dashscopeModel} 精核，不再静默失败。
                  </div>
                ) : (
                  <ApiKeyField
                    title="字节火山方舟 豆包 API Key"
                    providerKey="doubao"
                    isSet={keySetMap.doubao}
                    masked={maskedMap.doubao}
                    draftValue={draftKeys.doubao}
                    editing={editingKey.doubao}
                    onDraftChange={(v) => setDraftKeys((p) => ({ ...p, doubao: v }))}
                    onStartEdit={() => setEditingKey((p) => ({ ...p, doubao: true }))}
                    onCancelEdit={() => {
                      setEditingKey((p) => ({ ...p, doubao: false }))
                      setDraftKeys((p) => ({ ...p, doubao: '' }))
                    }}
                    onClearSaved={() => handleClearKey('doubao')}
                    placeholder="粘贴火山方舟官方 API Key（非百炼 sk-ws-...）"
                  />
                )}

                <div className="grid gap-3 sm:grid-cols-2">
                  <ModelComboInput
                    label="视觉模型（也可粘贴 ep- 接入点 ID）"
                    value={doubaoModel}
                    options={DOUBAO_MODELS}
                    onChange={setDoubaoModel}
                    placeholder="doubao-seed-2.1-pro 或 ep-2026..."
                  />
                  <div>
                    <label className="field-label">Base URL</label>
                    <input
                      value={doubaoBaseUrl}
                      onChange={(e) => setDoubaoBaseUrl(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                </div>
                <div className="flex items-center justify-end gap-3 text-2xs">
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('doubao')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'doubao' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试豆包连通
                  </button>
                  <a
                    href="https://console.volcengine.com/ark"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-ink hover:underline"
                  >
                    火山方舟控制台 <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            )}

            {activeCloudTab === 'deepseek' && (
              <div className="space-y-4 pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line bg-well px-3 py-2">
                  <span className="text-xs text-dim">接入通道</span>
                  <div className="seg" role="group" aria-label="DeepSeek 接入通道">
                    <button
                      type="button"
                      aria-pressed={deepseekViaBailian}
                      onClick={() => {
                        setDeepseekBaseUrl(
                          dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                        )
                        if (deepseekModel === 'deepseek-flash') setDeepseekModel('deepseek-v4.1-flash')
                      }}
                    >
                      阿里云百炼（复用 Key）
                    </button>
                    <button
                      type="button"
                      aria-pressed={!deepseekViaBailian}
                      onClick={() => setDeepseekBaseUrl('https://api.deepseek.com/v1')}
                    >
                      DeepSeek 官方
                    </button>
                  </div>
                </div>

                {deepseekViaBailian ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line-2 bg-well px-3 py-2 text-xs">
                    <span className={keySetMap.dashscope ? 'text-ok' : 'text-warn'}>
                      {keySetMap.dashscope
                        ? `复用「阿里云百炼」API Key（${maskedMap.dashscope}），无需重复填写`
                        : '尚未配置阿里云百炼 API Key，请先在「阿里云百炼」标签填写'}
                    </span>
                    <button
                      type="button"
                      onClick={() => setActiveCloudTab('dashscope')}
                      className="btn btn-sm"
                    >
                      {keySetMap.dashscope ? '查看百炼 Key' : '去填写百炼 Key'}
                    </button>
                  </div>
                ) : (
                  <ApiKeyField
                    title="DeepSeek 官方 API Key"
                    providerKey="deepseek"
                    isSet={keySetMap.deepseek}
                    masked={maskedMap.deepseek}
                    draftValue={draftKeys.deepseek}
                    editing={editingKey.deepseek}
                    onDraftChange={(v) => setDraftKeys((p) => ({ ...p, deepseek: v }))}
                    onStartEdit={() => setEditingKey((p) => ({ ...p, deepseek: true }))}
                    onCancelEdit={() => {
                      setEditingKey((p) => ({ ...p, deepseek: false }))
                      setDraftKeys((p) => ({ ...p, deepseek: '' }))
                    }}
                    onClearSaved={() => handleClearKey('deepseek')}
                    placeholder="粘贴 DeepSeek 官方 API Key（sk-...）"
                  />
                )}

                <div className="grid gap-3 sm:grid-cols-2">
                  <ModelComboInput
                    label="模型 ID"
                    value={deepseekModel}
                    options={DEEPSEEK_MODELS}
                    onChange={setDeepseekModel}
                  />
                  <div>
                    <label className="field-label">Base URL</label>
                    <input
                      value={deepseekBaseUrl}
                      onChange={(e) => setDeepseekBaseUrl(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                </div>
                <div className="flex items-center justify-end gap-3 text-2xs">
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('deepseek')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'deepseek' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试 DeepSeek 连通
                  </button>
                  <a
                    href="https://platform.deepseek.com/api_keys"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-ink hover:underline"
                  >
                    DeepSeek 开放平台 <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            )}

            {activeCloudTab === 'zhipu' && (
              <div className="space-y-4 pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line bg-well px-3 py-2">
                  <span className="text-xs text-dim">接入通道</span>
                  <div className="seg" role="group" aria-label="智谱接入通道">
                    <button
                      type="button"
                      aria-pressed={zhipuViaBailian}
                      onClick={() =>
                        setZhipuBaseUrl(
                          dashscopeBaseUrl || 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                        )
                      }
                    >
                      阿里云百炼（复用 Key）
                    </button>
                    <button
                      type="button"
                      aria-pressed={!zhipuViaBailian}
                      onClick={() => setZhipuBaseUrl('https://open.bigmodel.cn/api/paas/v4')}
                    >
                      智谱官方
                    </button>
                  </div>
                </div>

                {zhipuViaBailian ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-ctl border border-line-2 bg-well px-3 py-2 text-xs">
                    <span className={keySetMap.dashscope ? 'text-ok' : 'text-warn'}>
                      {keySetMap.dashscope
                        ? `复用「阿里云百炼」API Key（${maskedMap.dashscope}），无需重复填写`
                        : '尚未配置阿里云百炼 API Key，请先在「阿里云百炼」标签填写'}
                    </span>
                    <button
                      type="button"
                      onClick={() => setActiveCloudTab('dashscope')}
                      className="btn btn-sm"
                    >
                      {keySetMap.dashscope ? '查看百炼 Key' : '去填写百炼 Key'}
                    </button>
                  </div>
                ) : (
                  <ApiKeyField
                    title="智谱清言官方 BigModel API Key"
                    providerKey="zhipu"
                    isSet={keySetMap.zhipu}
                    masked={maskedMap.zhipu}
                    draftValue={draftKeys.zhipu}
                    editing={editingKey.zhipu}
                    onDraftChange={(v) => setDraftKeys((p) => ({ ...p, zhipu: v }))}
                    onStartEdit={() => setEditingKey((p) => ({ ...p, zhipu: true }))}
                    onCancelEdit={() => {
                      setEditingKey((p) => ({ ...p, zhipu: false }))
                      setDraftKeys((p) => ({ ...p, zhipu: '' }))
                    }}
                    onClearSaved={() => handleClearKey('zhipu')}
                    placeholder="粘贴智谱开放平台 API Key"
                  />
                )}

                <div className="grid gap-3 sm:grid-cols-2">
                  <ModelComboInput
                    label="模型 ID"
                    value={zhipuModel}
                    options={ZHIPU_MODELS}
                    onChange={setZhipuModel}
                  />
                  <div>
                    <label className="field-label">Base URL</label>
                    <input
                      value={zhipuBaseUrl}
                      onChange={(e) => setZhipuBaseUrl(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                </div>
                <div className="flex items-center justify-end gap-3 text-2xs">
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('zhipu')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'zhipu' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试智谱连通
                  </button>
                  <a
                    href="https://open.bigmodel.cn/usercenter/apikeys"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-ink hover:underline"
                  >
                    智谱开放平台 <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            )}

            {activeCloudTab === 'gemini' && (
              <div className="space-y-3 pt-1">
                <ApiKeyField
                  title="Google Gemini API Key"
                  providerKey="gemini"
                  isSet={keySetMap.gemini}
                  masked={maskedMap.gemini}
                  draftValue={draftKeys.gemini}
                  editing={editingKey.gemini}
                  onDraftChange={(v) => setDraftKeys((p) => ({ ...p, gemini: v }))}
                  onStartEdit={() => setEditingKey((p) => ({ ...p, gemini: true }))}
                  onCancelEdit={() => {
                    setEditingKey((p) => ({ ...p, gemini: false }))
                    setDraftKeys((p) => ({ ...p, gemini: '' }))
                  }}
                  onClearSaved={() => handleClearKey('gemini')}
                  placeholder="粘贴 Google AI Studio Key"
                />
                <div className="flex items-end gap-2">
                  <div className="min-w-0 flex-1">
                    <ModelComboInput
                      label="Gemini 模型"
                      value={geminiModel}
                      options={geminiModels}
                      onChange={setGeminiModel}
                    />
                  </div>
                  <button
                    type="button"
                    disabled={loadingModels}
                    onClick={loadLiveGeminiModels}
                    className="btn btn-sm mb-1"
                  >
                    <RefreshCw className={`h-3 w-3 ${loadingModels ? 'animate-spin' : ''}`} />
                    刷新列表
                  </button>
                </div>
                <div className="flex items-center justify-end gap-3 text-2xs">
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('gemini')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'gemini' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试 Gemini 连通
                  </button>
                  <a
                    href="https://aistudio.google.com/apikey"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-ink hover:underline"
                  >
                    AI Studio <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            )}

            {activeCloudTab === 'openai' && (
              <div className="space-y-3 pt-1">
                <ApiKeyField
                  title="OpenAI / OpenRouter / 硅基流动 / Groq 兼容 API Key"
                  providerKey="openai"
                  isSet={keySetMap.openai}
                  masked={maskedMap.openai}
                  draftValue={draftKeys.openai}
                  editing={editingKey.openai}
                  onDraftChange={(v) => setDraftKeys((p) => ({ ...p, openai: v }))}
                  onStartEdit={() => setEditingKey((p) => ({ ...p, openai: true }))}
                  onCancelEdit={() => {
                    setEditingKey((p) => ({ ...p, openai: false }))
                    setDraftKeys((p) => ({ ...p, openai: '' }))
                  }}
                  onClearSaved={() => handleClearKey('openai')}
                  placeholder="粘贴 API Key（sk-...）"
                />
                <div className="grid gap-3 sm:grid-cols-3">
                  <div>
                    <label className="field-label">推理模型</label>
                    <input
                      value={openaiModel}
                      onChange={(e) => setOpenaiModel(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                  <div>
                    <label className="field-label">云端 Whisper 模型</label>
                    <input
                      value={openaiAsrModel}
                      onChange={(e) => setOpenaiAsrModel(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                  <div>
                    <label className="field-label">Base URL</label>
                    <input
                      value={openaiBaseUrl}
                      onChange={(e) => setOpenaiBaseUrl(e.target.value)}
                      className="field num w-full"
                    />
                  </div>
                </div>
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={testingTab !== null || saving}
                    onClick={() => handleTestSpecific('openai_compatible')}
                    className="btn btn-sm"
                  >
                    {testingTab === 'openai_compatible' && <Loader2 className="h-3 w-3 animate-spin" />}
                    测试兼容接口连通
                  </button>
                </div>
              </div>
            )}
          </div>
            </>
          )}
          {section === 'local' && (
            <>
          {/* Local Best-Only Pipeline Settings */}
          <div>
            <h3 className="mb-4 text-[13px] font-bold text-ink">本机引擎</h3>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="field-label">本机语音模型</label>
                <div className="text-xs text-ink-2">
                  Whisper large-v3-turbo （已缓存）
                </div>
              </div>
              <div>
                <label className="field-label">本机视觉语言模型</label>
                <div className="text-xs text-ink-2">
                  MLX / Ollama Qwen2.5-VL-7B （已缓存）
                </div>
              </div>
            </div>

            {provider === 'ollama' && (
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="field-label">Ollama 地址</label>
                  <input
                    value={ollamaUrl}
                    onChange={(e) => setOllamaUrl(e.target.value)}
                    className="field num w-full"
                  />
                </div>
                <div>
                  <label className="field-label">Ollama 模型</label>
                  <input
                    value={ollamaModel}
                    onChange={(e) => setOllamaModel(e.target.value)}
                    className="field num w-full"
                  />
                </div>
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="field-label">像素级 FACS 肌肉动作（AU）精测引擎</label>
                <select
                  value={neuralAuModel}
                  onChange={(e) => setNeuralAuModel(e.target.value as NeuralAUModel)}
                  className="field w-full"
                >
                  <option value="swin_tiny_stage2">OpenGraphAU Swin-Tiny Stage2 (41-AU + 左右不对称 · 本机 MPS 推荐)</option>
                  <option value="resnet50_stage2">OpenGraphAU ResNet-50 Stage2 (41-AU · 轻量高速)</option>
                  <option value="swin_base_stage1">OpenGraphAU Swin-Base (41-AU 发烧旗舰 · 本机较慢 / A100 自动启用)</option>
                  <option value="off">关闭（仅用 MediaPipe 52 Blendshapes 几何换算）</option>
                </select>
              </div>
              <div>
                <label className="field-label">表情分类与效价唤醒度（Valence / Arousal）</label>
                <select
                  value={emotionModel}
                  onChange={(e) => setEmotionModel(e.target.value as EmotionModelName)}
                  className="field w-full"
                >
                  <option value="enet_b2_hybrid">EmotiEffLib B2 + MobileViT 融合（8类+VA 更高精度 · 推荐）</option>
                  <option value="mobilevit_va_mtl">MobileViT-VA-MTL（Transformer 单模型均衡）</option>
                  <option value="enet_b0_8_va_mtl">EfficientNet-B0-VA（经典极速轻量）</option>
                </select>
              </div>
            </div>

            <div className="mt-3 space-y-2">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={enableSmirk3d}
                  onChange={(e) => setEnableSmirk3d(e.target.checked)}
                />
                本机启用 SMIRK CVPR 2024 3D 表情重建（50 维 FLAME 参数解耦 · Colab A100 默认自动开启）
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={saveDenseFaceMesh}
                  onChange={(e) => setSaveDenseFaceMesh(e.target.checked)}
                />
                保存 MediaPipe 478 点全脸 3D 网格（播放器 HUD 支持「关 / 18点 / 478网格」切换）
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={enableVoiceprint}
                  onChange={(e) => setEnableVoiceprint(e.target.checked)}
                />
                启用 FunASR CAM++ 本地声纹分离（补强多人对话防串人）
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={enableFunasr}
                  onChange={(e) => setEnableFunasr(e.target.checked)}
                />
                启用 FunASR SenseVoiceSmall 神经语音情绪与笑声/叹气事件识别
              </label>
            </div>
          </div>
          {/* Local Readiness Badges */}
          {settingsData && (
            <div className="border-t border-line pt-5 text-xs">
              <h3 className="mb-3 text-[13px] font-bold text-ink">就绪状态</h3>
              <div className="flex flex-wrap gap-2">
                {Object.entries(settingsData.models_status).map(([name, ok]) => (
                  <span
                    key={name}
                    className={`num inline-flex items-center gap-1 rounded-ctl border px-2 py-0.5 text-2xs ${
                      ok
                        ? 'border-ok/30 bg-ok/10 text-ok'
                        : 'border-warn/30 bg-warn/10 text-warn'
                    }`}
                  >
                    {ok ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                    {name}
                  </span>
                ))}
                {cap && (
                  <>
                    <span className="num inline-flex items-center gap-1 rounded-ctl border border-ok/30 bg-ok/10 px-2 py-0.5 text-2xs text-ok">
                      {cap.funasr_installed ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                      SenseVoice + CAM++声纹
                    </span>
                    <span className="num inline-flex items-center gap-1 rounded-ctl border border-ok/30 bg-ok/10 px-2 py-0.5 text-2xs text-ok">
                      {cap.mlx_vlm_installed ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                      MLX Qwen2.5-VL-7B
                    </span>
                  </>
                )}
              </div>
            </div>
          )}
            </>
          )}
        </div>
      </div>
    </Modal>
  )
}
