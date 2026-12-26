import type {
  ASRProvider,
  ColabGPUTier,
  ColabHunterSnapshot,
  ColabPoolSnapshot,
  ColabStatus,
  ComputeTarget,
  ConfirmedSpeakerGroup,
  FaceMeshPayload,
  LLMProvider,
  PromptProfile,
  SessionAnalysisResult,
  SessionMetadata,
  SettingsResponse,
  SpeakerDiscoveryResult,
  VisionVerifyMode,
} from '../types/analysis'

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok || res.status === 202) {
    let msg = `请求失败 (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) msg = String(data.detail)
    } catch {
      // ignore
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export async function listSessions(): Promise<SessionMetadata[]> {
  return jsonFetch<SessionMetadata[]>('/api/sessions')
}

export async function getSessionResult(sessionId: string): Promise<SessionAnalysisResult> {
  return jsonFetch<SessionAnalysisResult>(`/api/sessions/${sessionId}`)
}

export function prepareVideoSession(params: {
  file: File
  title?: string
  onUploadProgress?: (info: { loaded: number; total: number; pct: number }) => void
}): { promise: Promise<SpeakerDiscoveryResult>; abort: () => void } {
  const fd = new FormData()
  fd.append('file', params.file)
  if (params.title) fd.append('title', params.title)

  const xhr = new XMLHttpRequest()
  const promise = new Promise<SpeakerDiscoveryResult>((resolve, reject) => {
    xhr.open('POST', '/api/sessions/prepare', true)
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && params.onUploadProgress) {
        params.onUploadProgress({
          loaded: ev.loaded,
          total: ev.total,
          pct: Math.round((ev.loaded / Math.max(1, ev.total)) * 100),
        })
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as SpeakerDiscoveryResult)
        } catch {
          reject(new Error('服务器返回格式异常'))
        }
      } else {
        let msg = `上传预检失败 (${xhr.status})`
        try {
          const parsed = JSON.parse(xhr.responseText)
          if (parsed?.detail) msg = String(parsed.detail)
        } catch {
          // ignore
        }
        reject(new Error(msg))
      }
    }
    xhr.onerror = () => reject(new Error('网络连接中断，请确认后端服务正在运行'))
    xhr.onabort = () => reject(new Error('已取消视频上传'))
    xhr.send(fd)
  })

  return { promise, abort: () => xhr.abort() }
}

export async function getSessionDiscovery(sessionId: string): Promise<SpeakerDiscoveryResult> {
  return jsonFetch<SpeakerDiscoveryResult>(`/api/sessions/${sessionId}/discovery`)
}

export async function startConfirmedSession(
  sessionId: string,
  body: {
    confirmed_speakers: ConfirmedSpeakerGroup[]
    expected_speaker_count?: number
    compute_target?: ComputeTarget
    colab_gpu_tier?: ColabGPUTier
    colab_vlm_model?: string
    gdrive_auto_backup?: boolean
    asr_provider?: ASRProvider
    vision_verify_mode?: VisionVerifyMode
    llm_provider?: LLMProvider
    analysis_fps?: number
    focus_context?: string
  },
): Promise<SessionMetadata> {
  return jsonFetch<SessionMetadata>(`/api/sessions/${sessionId}/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export async function mergeSessionSpeakers(
  sessionId: string,
  groups: ConfirmedSpeakerGroup[],
  reanalyzeLlm = false,
): Promise<SessionAnalysisResult> {
  return jsonFetch<SessionAnalysisResult>(`/api/sessions/${sessionId}/merge-speakers`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ groups, reanalyze_llm: reanalyzeLlm }),
  })
}

export async function updateUtteranceSpeaker(
  sessionId: string,
  uttId: string,
  speakerId: string,
): Promise<SessionAnalysisResult> {
  return jsonFetch<SessionAnalysisResult>(
    `/api/sessions/${sessionId}/utterances/${encodeURIComponent(uttId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speaker_id: speakerId }),
    },
  )
}

export async function rediarizeSessionSpeakers(
  sessionId: string,
  reanalyzeLlm = false,
): Promise<SessionAnalysisResult> {
  return jsonFetch<SessionAnalysisResult>(
    `/api/sessions/${encodeURIComponent(sessionId)}/rediarize?reanalyze_llm=${reanalyzeLlm ? 'true' : 'false'}`,
    { method: 'POST' },
  )
}

export async function cancelSession(
  sessionId: string,
  cleanupFiles = false,
): Promise<SessionMetadata> {
  return jsonFetch<SessionMetadata>(
    `/api/sessions/${sessionId}/cancel?cleanup_files=${cleanupFiles ? 'true' : 'false'}`,
    { method: 'POST' },
  )
}

export async function retrySession(
  sessionId: string,
  params?: {
    provider?: LLMProvider
    asr_provider?: ASRProvider
    vision_verify_mode?: VisionVerifyMode
    analysis_fps?: number
    focus_context?: string
  },
): Promise<SessionMetadata> {
  return jsonFetch<SessionMetadata>(`/api/sessions/${sessionId}/retry`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params || {}),
  })
}

export function subscribeSessionProgress(
  sessionId: string,
  onUpdate: (meta: SessionMetadata) => void,
  onError?: (err: unknown) => void,
): () => void {
  let closed = false
  let timer: number | undefined
  let failures = 0
  let es: EventSource
  const close = () => {
    closed = true
    window.clearTimeout(timer)
    es.close()
  }
  const deliver = (meta: SessionMetadata) => {
    if (closed) return
    if (meta.status !== 'processing' && meta.status !== 'queued') close()
    onUpdate(meta)
  }
  const connect = () => {
    if (closed) return
    const stream = new EventSource('/api/sessions/' + sessionId + '/progress')
    es = stream
    stream.onmessage = (ev) => {
      if (stream !== es || closed) return
      try {
        deliver(JSON.parse(ev.data))
        failures = 0
      } catch (err) {
        onError?.(err)
      }
    }
    stream.onerror = (err) => {
      stream.close()
      if (closed || stream !== es) return
      onError?.(err)
      timer = window.setTimeout(async () => {
        try {
          const res = await fetch('/api/sessions/' + sessionId + '/status', { signal: AbortSignal.timeout(8000) })
          if (res.ok) deliver(await res.json())
          else if (res.status === 404) deliver({ status: 'cancelled', session_id: sessionId } as SessionMetadata)
        } catch { /* Retry via a fresh event stream. */ }
        connect()
      }, Math.min(15000, 1000 * 2 ** failures++))
    }
  }
  connect()
  return close
}

export async function reanalyzeSessionLLM(
  sessionId: string,
  provider?: LLMProvider,
  focusContext = '',
  promptProfileId?: string,
): Promise<SessionAnalysisResult> {
  return jsonFetch<SessionAnalysisResult>(`/api/sessions/${sessionId}/reanalyze-llm`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      provider,
      focus_context: focusContext,
      prompt_profile_id: promptProfileId || undefined,
    }),
  })
}

export async function attachSessionRecording(
  sessionId: string,
  blob: Blob,
  filename = 'webcam_recording.webm',
  onProgress?: (pct: number) => void,
): Promise<SessionMetadata> {
  const fd = new FormData()
  fd.append('file', blob, filename)
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/sessions/' + sessionId + '/attach-recording')
    xhr.responseType = 'json'
    xhr.timeout = 600000
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.(Math.round(event.loaded * 100 / event.total))
    }
    xhr.onerror = xhr.ontimeout = xhr.onabort = () => reject(new Error('录像上传中断'))
    xhr.onload = () => {
      if (xhr.status === 200 && xhr.response?.session_id === sessionId) resolve(xhr.response)
      else reject(new Error('录像未保存'))
    }
    xhr.send(fd)
  })
}

export async function deleteSession(sessionId: string): Promise<void> {
  await jsonFetch(`/api/sessions/${sessionId}`, { method: 'DELETE' })
}

export async function fetchSettings(): Promise<SettingsResponse> {
  return jsonFetch<SettingsResponse>('/api/settings')
}

export async function saveSettings(patch: Record<string, unknown>): Promise<SettingsResponse> {
  return jsonFetch<SettingsResponse>('/api/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
}

export async function testProvider(
  provider?: LLMProvider,
): Promise<{ ok: boolean; provider: string; message: string }> {
  return jsonFetch('/api/settings/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ provider }),
  })
}

export type SecretProviderKey =
  | 'gemini'
  | 'dashscope'
  | 'doubao'
  | 'zhipu'
  | 'deepseek'
  | 'openai'

export async function revealApiKey(
  provider: SecretProviderKey,
): Promise<{ provider: string; api_key: string }> {
  return jsonFetch(`/api/settings/reveal-key?provider=${provider}`)
}

export async function fetchColabStatus(): Promise<ColabStatus> {
  return jsonFetch<ColabStatus>('/api/colab/status')
}

export async function fetchColabPool(): Promise<ColabPoolSnapshot> {
  return jsonFetch<ColabPoolSnapshot>('/api/colab/pool')
}

export async function releaseColabGpu(
  force = false,
): Promise<{ ok: boolean; busy?: boolean; released?: boolean; message: string }> {
  return jsonFetch<{ ok: boolean; busy?: boolean; released?: boolean; message: string }>(
    `/api/colab/release?force=${force ? 'true' : 'false'}`,
    { method: 'POST' },
  )
}

export async function setColabReleaseAfterQueue(enabled: boolean): Promise<ColabPoolSnapshot> {
  return jsonFetch<ColabPoolSnapshot>('/api/colab/release-after-queue', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  })
}

export async function sendColabClientPing(clientId: string, userActive: boolean): Promise<void> {
  try {
    await fetch('/api/colab/client-ping', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ client_id: clientId, user_active: userActive }),
      keepalive: true,
    })
  } catch {
    // ignore transient network glitches
  }
}

export function sendColabClientLeaveBeacon(clientId: string): void {
  const payload = JSON.stringify({ client_id: clientId })
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
      const blob = new Blob([payload], { type: 'application/json' })
      if (navigator.sendBeacon('/api/colab/client-leave', blob)) return
    }
  } catch {
    // fallback below
  }
  try {
    void fetch('/api/colab/client-leave', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: payload,
      keepalive: true,
    })
  } catch {
    // ignore on unload
  }
}

export async function stopAllColabGpus(): Promise<{ ok: boolean; message: string }> {
  return jsonFetch<{ ok: boolean; message: string }>('/api/colab/stop-all', {
    method: 'POST',
  })
}

export async function startColabHunter(params: {
  target_tier?: 'A100' | 'H100'
  high_mem?: boolean
  interval_sec?: number
  auto_prewarm?: boolean
}): Promise<ColabHunterSnapshot> {
  return jsonFetch<ColabHunterSnapshot>('/api/colab/hunter/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
}

export async function stopColabHunter(): Promise<ColabHunterSnapshot> {
  return jsonFetch<ColabHunterSnapshot>('/api/colab/hunter/stop', {
    method: 'POST',
  })
}

export async function fetchSessionFaceMesh(sessionId: string): Promise<FaceMeshPayload | null> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/face-mesh`)
  if (res.status === 404) return null
  if (!res.ok) throw new Error(`加载全脸网格失败 (${res.status})`)
  return res.json() as Promise<FaceMeshPayload>
}

export async function backupSessionToGdrive(
  sessionId: string,
): Promise<{ ok: boolean; path: string }> {
  return jsonFetch<{ ok: boolean; path: string }>(`/api/sessions/${sessionId}/backup-gdrive`, {
    method: 'POST',
  })
}

export async function fetchGeminiModels(): Promise<{
  models: { id: string; label: string; tier: string }[]
  current_model: string
}> {
  return jsonFetch('/api/settings/gemini-models')
}

export async function fetchPromptProfiles(): Promise<{
  profiles: PromptProfile[]
  active_profile_id: string
}> {
  return jsonFetch('/api/settings/prompts')
}

export async function savePromptProfile(
  profile: PromptProfile,
  activate = false,
): Promise<{ saved: PromptProfile; profiles: PromptProfile[]; active_profile_id: string }> {
  return jsonFetch('/api/settings/prompts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ profile, activate }),
  })
}

export async function activatePromptProfile(
  profileId: string,
): Promise<{ active_profile_id: string; profiles: PromptProfile[] }> {
  return jsonFetch(`/api/settings/prompts/${encodeURIComponent(profileId)}/activate`, {
    method: 'POST',
  })
}

export async function deleteOrResetPromptProfile(
  profileId: string,
): Promise<{ profiles: PromptProfile[]; active_profile_id: string }> {
  return jsonFetch(`/api/settings/prompts/${encodeURIComponent(profileId)}`, {
    method: 'DELETE',
  })
}

export async function exportPromptShareCode(
  profileId: string,
): Promise<{ profile_id: string; code: string }> {
  return jsonFetch(`/api/settings/prompts/${encodeURIComponent(profileId)}/share-code`)
}

export async function importPromptShareCode(
  code: string,
  activate = true,
): Promise<{ saved: PromptProfile; profiles: PromptProfile[]; active_profile_id: string }> {
  return jsonFetch('/api/settings/prompts/import-code', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code, activate }),
  })
}

export function getVideoUrl(sessionId: string): string {
  return `/api/sessions/${sessionId}/media/video`
}

export function getCropUrl(sessionId: string, filename?: string | null): string | null {
  if (!filename) return null
  return `/api/sessions/${sessionId}/media/crops/${encodeURIComponent(filename)}`
}

export function getExportUrl(sessionId: string, format: 'markdown' | 'json'): string {
  return `/api/sessions/${sessionId}/export?format=${format}`
}

export type ShareHtmlQuality = 'compact' | 'balanced' | 'high' | 'none'

export async function downloadSessionHtmlReplay(
  sessionId: string,
  quality: ShareHtmlQuality = 'balanced',
  includeMesh = true,
): Promise<{ filename: string; sizeMb: number }> {
  const url = `/api/sessions/${encodeURIComponent(sessionId)}/export-html?quality=${quality}&include_mesh=${includeMesh ? 'true' : 'false'}`
  const res = await fetch(url)
  if (!res.ok) {
    let msg = `导出失败 (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) msg = String(data.detail)
    } catch {
      // ignore
    }
    throw new Error(msg)
  }
  const cd = res.headers.get('content-disposition') || ''
  let filename = `AffectLens_${sessionId.slice(0, 8)}_回放.html`
  const utf8Match = cd.match(/filename\*=UTF-8''([^;]+)/i)
  if (utf8Match?.[1]) {
    try {
      filename = decodeURIComponent(utf8Match[1])
    } catch {
      // keep fallback
    }
  } else {
    const plainMatch = cd.match(/filename="([^"]+)"/i)
    if (plainMatch?.[1]) filename = plainMatch[1]
  }
  const blob = await res.blob()
  const blobUrl = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = blobUrl
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 3000)
  return { filename, sizeMb: Number((blob.size / (1024 * 1024)).toFixed(2)) }
}
