export const EMOTION_META: Record<
  string,
  { label: string; color: string; bgClass: string; textClass: string }
> = {
  happiness: {
    label: '愉悦',
    color: '#66ba91',
    bgClass: 'bg-ok/10 border-ok/40',
    textClass: 'text-ok',
  },
  neutral: {
    label: '平静',
    color: '#9ba7ad',
    bgClass: 'bg-dim/10 border-dim/40',
    textClass: 'text-dim',
  },
  surprise: {
    label: '惊讶',
    color: '#74aee0',
    bgClass: 'bg-info/10 border-info/40',
    textClass: 'text-info',
  },
  sadness: {
    label: '悲伤',
    color: '#7f8fd9',
    bgClass: 'bg-sad/10 border-sad/40',
    textClass: 'text-sad',
  },
  fear: {
    label: '紧张/恐惧',
    color: '#ab97d6',
    bgClass: 'bg-alt/10 border-alt/40',
    textClass: 'text-alt',
  },
  anger: {
    label: '愤怒',
    color: '#ee7a6e',
    bgClass: 'bg-crit/10 border-crit/40',
    textClass: 'text-crit',
  },
  disgust: {
    label: '厌恶',
    color: '#dd9f55',
    bgClass: 'bg-warn/10 border-warn/40',
    textClass: 'text-warn',
  },
  contempt: {
    label: '轻蔑',
    color: '#d583ab',
    bgClass: 'bg-contempt/10 border-contempt/40',
    textClass: 'text-contempt',
  },
}

export const AU_DESCRIPTIONS: Record<string, string> = {
  AU1: '内眉上挑 (担忧/悲伤)',
  AU2: '外眉上挑 (惊讶/质疑)',
  AU4: '眉心下压 (皱眉/专注/怒)',
  AU5: '上睑抬起 (警觉/惊讶)',
  AU6: '颧肌眼周联动 (杜兴真笑)',
  AU7: '眼睑紧绷 (防御/怀疑)',
  AU9: '鼻翼抽皱 (厌恶/排斥)',
  AU10: '上唇抬起 (反感/不屑)',
  AU12: '嘴角上扬 (微笑)',
  AU14: '单侧酒窝/收紧 (轻蔑)',
  AU15: '嘴角下拉 (悲伤/遗憾)',
  AU17: '下巴抬升 (怀疑/犹豫)',
  AU20: '唇部水平拉伸 (恐惧/紧绷)',
  AU23_24: '双唇紧抿/内卷 (克制/压抑)',
  AU45: '眨眼动作',
}

export const PROVIDER_LABELS: Record<string, string> = {
  deepseek: '云端 · DeepSeek 深度心理推理 (deepseek-v4-pro / flash)',
  dashscope: '云端 · 阿里云百炼 通义千问 (qwen4-max / qwen3-vl)',
  doubao: '云端 · 字节火山方舟 豆包 (doubao-seed-2.1-pro)',
  zhipu: '云端 · 智谱清言 (glm-5.4 / glm-5.3-flash)',
  gemini: '云端 · Google Gemini 多模态',
  openai_compatible: '云端 · OpenAI / OpenRouter / 硅基流动兼容',
  mlx: '本地最强 · Apple Silicon MLX (Qwen2.5-VL-7B)',
  ollama: '本地最强 · Ollama (qwen2.5vl:7b)',
  heuristic: '纯本地量化规则引擎（零开销）',
}

export const ASR_PROVIDER_LABELS: Record<string, string> = {
  dashscope: '云端 · 阿里云百炼 (qwen3.8-omni-flash · 中文口语最强)',
  local: '本地最强 · Whisper large-v3-turbo + CAM++ 声纹 + SenseVoice',
  gemini: '云端 · Google Gemini 原生音频转写与说话人分离',
  openai_compatible: '云端 · OpenAI / Groq / 硅基流动 Whisper 接口',
}

export const VISION_VERIFY_LABELS: Record<string, string> = {
  doubao: '本地视觉提取 + 字节豆包精核微表情 (doubao-seed-2.1-pro)',
  dashscope: '本地视觉提取 + 阿里云百炼精核微表情 (qwen4-max)',
  zhipu: '本地视觉提取 + 智谱精核微表情 (glm-5.4)',
  gemini: '本地视觉提取 + Google Gemini 精核微表情',
  openai_compatible: '本地视觉提取 + OpenAI / 兼容 VLM 精核',
  cloud_vlm: '本地视觉提取 + 自动选用已配置云端 VLM',
  local: '纯本地视觉提取（MediaPipe 52 Blendshapes + EmotiEffLib）',
}

export function formatVisionVerifyLabel(mode: string, fps?: number): string {
  const f = fps && fps > 0 ? `${fps} FPS` : ''
  const prefix = f ? `本地 ${f} 采样` : '本地视觉采样'
  switch (mode) {
    case 'doubao':
      return `${prefix} + 字节豆包精核微表情 (doubao-seed-2.1-pro)`
    case 'dashscope':
      return `${prefix} + 阿里云百炼精核微表情 (qwen4-max)`
    case 'zhipu':
      return `${prefix} + 智谱精核微表情 (glm-5.4)`
    case 'gemini':
      return `${prefix} + Google Gemini 精核微表情`
    case 'openai_compatible':
      return `${prefix} + OpenAI / 兼容 VLM 精核`
    case 'cloud_vlm':
      return `${prefix} + 自动选用已配置云端 VLM`
    case 'local':
      return f
        ? `纯本地 ${f} 采样（MediaPipe 52 Blendshapes + EmotiEffLib）`
        : VISION_VERIFY_LABELS.local
    default:
      return VISION_VERIFY_LABELS[mode] || mode
  }
}

export function formatTime(sec: number, showDecimal = true): string {
  const s = Math.max(0, sec)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  if (showDecimal) {
    return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`
  }
  return `${String(mins).padStart(2, '0')}:${String(Math.floor(rem)).padStart(2, '0')}`
}

export function congruenceBadge(score: number): {
  label: string
  className: string
  barColor: string
} {
  if (score >= 72) {
    return {
      label: '高一致',
      className: 'bg-ok/10 text-ok border-ok/40',
      barColor: '#66ba91',
    }
  }
  if (score >= 52) {
    return {
      label: '轻度线索',
      className: 'bg-warn/10 text-warn border-warn/40',
      barColor: '#dd9f55',
    }
  }
  return {
    label: '显著反差',
    className: 'bg-crit/10 text-crit border-crit/40',
    barColor: '#ee7a6e',
  }
}

export function duchenneBadge(label: string): { text: string; className: string } | null {
  if (label === 'genuine_duchenne') {
    return {
      text: '杜兴真笑',
      className: 'bg-ok/10 text-ok border-ok/40',
    }
  }
  if (label === 'polite_masked') {
    return {
      text: '礼貌/掩饰笑',
      className: 'bg-warn/10 text-warn border-warn/40',
    }
  }
  return null
}

export function vocalEmotionZh(emo: string): string {
  const map: Record<string, string> = {
    happy: '轻快/愉悦',
    angry: '急促/强硬',
    tense_fearful: '紧绷/波动',
    sad: '低沉/缓慢',
    disgust: '排斥/冷淡',
    surprised: '惊讶上扬',
    neutral: '平稳中性',
  }
  return map[emo] || emo
}
