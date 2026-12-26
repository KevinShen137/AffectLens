export type LLMProvider =
  | 'heuristic'
  | 'gemini'
  | 'dashscope'
  | 'doubao'
  | 'zhipu'
  | 'deepseek'
  | 'openai_compatible'
  | 'ollama'
  | 'mlx'

export type ASRProvider = 'local' | 'dashscope' | 'gemini' | 'openai_compatible'
export type ComputeTarget = 'local' | 'colab'
export type ColabGPUTier = 'A100' | 'H100' | 'L4'
export type NeuralAUModel = 'off' | 'swin_tiny_stage2' | 'resnet50_stage2' | 'swin_base_stage1'
export type EmotionModelName = 'enet_b2_hybrid' | 'mobilevit_va_mtl' | 'enet_b0_8_va_mtl'
export type VisionVerifyMode =
  | 'local'
  | 'doubao'
  | 'dashscope'
  | 'zhipu'
  | 'gemini'
  | 'openai_compatible'
  | 'cloud_vlm'

export interface BBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface HeadPose {
  yaw: number
  pitch: number
  roll: number
}

export interface GazeVector {
  x: number
  y: number
  aversion_deg: number
}

export interface FrameFaceOverlay {
  person_id: string
  bbox: BBox
  face_quality: number
  is_frontal: boolean
  is_active_speaker: boolean
  dominant_emotion: string
  emotion_confidence: number
  valence: number
  arousal: number
  duchenne_label: string
  duchenne_score: number
  gaze: GazeVector
  head_pose: HeadPose
  top_aus: [string, number][]
  stress_score: number
  cognitive_load_score: number
  landmarks_preview: [number, number][]
}

export interface FrameOverlaySample {
  t: number
  faces: FrameFaceOverlay[]
}

export interface MicroExpressionEvent {
  id: string
  person_id: string
  category: string
  label_zh: string
  onset_t: number
  apex_t: number
  offset_t: number
  duration_ms: number
  peak_z_score: number
  primary_aus: string[]
  au_deltas: Record<string, number>
  intensity: number
  description: string
  onset_crop?: string | null
  apex_crop?: string | null
  offset_crop?: string | null
  grid_crop?: string | null
  context_crop?: string | null
  event_type?: string
  sources?: string[]
  top_channels?: Record<string, unknown>[]
  during_utterance_id?: string | null
  cloud_vlm_note?: string | null
}

export interface TrackABaseline {
  person_id: string
  frame_count: number
  avg_blink_bpm: number
  gaze_aversion_ratio: number
  natural_asymmetry: number
  head_motion_baseline_dps: number
  muscle_variance_p10: number
  muscle_variance_median: number
  muscle_stats: Record<string, Record<string, number>>
}

export interface TrackBEvent {
  event_id: string
  timestamp: number
  start_time: number
  end_time: number
  category: 'paralinguistic' | 'body_language'
  cue_type: string
  description: string
  severity: number
  speaker_hint?: string | null
}

export interface ForensicFinding {
  event_id: string
  person_id: string
  timestamp: number
  start_time: number
  end_time: number
  event_type: string
  sources: string[]
  anomaly_score: number
  grid_crop?: string | null
  context_crop?: string | null
  transcript_window: string
  track_a_summary: string
  track_b_summary: string
  frame_sequence_notes: string
  expression_transition: string
  smile_authenticity: string
  speech_artifact_ruled_out: boolean
  body_context_note: string
  facs_aus_observed: string[]
  confidence: 'high' | 'medium' | 'low'
  model_name: string
  error: string
}

export interface InnerMonologueEntry {
  id: string
  person_id: string
  timestamp: number
  start_t: number
  end_t: number
  utterance_id?: string | null
  inner_thought: string
  trigger_cue: string
  psychological_shift: string
  confidence: 'high' | 'medium' | 'low'
}

export interface PromptProfile {
  id: string
  name: string
  description: string
  builtin: boolean
  track_b_prompt: string
  step3_forensic_prompt: string
  step4_mind_reader_prompt: string
}

export interface TimelinePoint {
  t: number
  emotions: Record<string, number>
  dominant_emotion: string
  valence: number
  arousal: number
  stress_score: number
  cognitive_load_score: number
  blink_rate_bpm: number
  gaze_aversion_deg: number
  duchenne_score: number
  aus: Record<string, number>
  is_speaking: boolean
}

export interface AcousticCue {
  pitch_mean_hz: number
  pitch_std_hz: number
  pitch_zscore: number
  energy_rms: number
  energy_zscore: number
  speech_rate_cps: number
  speech_rate_zscore: number
  pre_pause_sec: number
  internal_hesitation_ratio: number
  filler_words: string[]
  vocal_emotion: string
  vocal_emotion_scores: Record<string, number>
  audio_events: string[]
}

export interface ListenerReaction {
  person_id: string
  dominant_emotion: string
  valence: number
  note: string
}

export interface UtteranceAnalysis {
  id: string
  index: number
  start_t: number
  end_t: number
  text: string
  language: string
  speaker_id: string
  speaker_confidence: number
  voice_cluster_id?: string | null
  listener_ids: string[]
  text_sentiment: 'positive' | 'negative' | 'neutral' | 'mixed'
  linguistic_cues: string[]
  acoustic: AcousticCue
  dominant_face_emotion: string
  mean_valence: number
  mean_arousal: number
  head_gesture: 'none' | 'nod' | 'shake' | 'tilt' | 'still'
  duchenne_label: string
  micro_expression_ids: string[]
  stress_score: number
  cognitive_load_score: number
  congruence_score: number
  credibility_cue_level: 'high_congruence' | 'moderate_cues' | 'notable_incongruence'
  evidence_tags: string[]
  inferred_thought: string
  listener_reactions: ListenerReaction[]
}

export interface PersonSummary {
  person_id: string
  display_name: string
  avatar_crop?: string | null
  appearance_ratio: number
  speaking_duration_sec: number
  utterance_count: number
  frontal_quality_avg: number
  dominant_emotions: Record<string, number>
  mean_valence: number
  mean_arousal: number
  mean_stress: number
  peak_stress: number
  mean_cognitive_load: number
  peak_cognitive_load: number
  mean_congruence: number
  baseline_blink_bpm: number
  smile_stats: {
    genuine: number
    polite_masked: number
    total: number
  }
  micro_expression_count: number
  timeline: TimelinePoint[]
}

export interface InferredThoughtItem {
  title: string
  detail: string
  timestamps: number[]
  confidence: 'high' | 'medium' | 'low'
}

export interface CredibilityCueMoment {
  timestamp: number
  person_id: string
  label: string
  evidence: string
}

export interface CredibilityAssessment {
  summary: string
  key_incongruence_moments: CredibilityCueMoment[]
  high_congruence_moments: CredibilityCueMoment[]
  benign_alternatives: string[]
}

export interface DeepReport {
  provider: string
  model_name: string
  generated_at: string
  disclaimer: string
  overall_congruence_score: number
  overall_stress_score: number
  overall_cognitive_load: number
  emotional_arc_summary: string
  inner_monologue_summary?: string
  inferred_thoughts_and_subtext: InferredThoughtItem[]
  defense_mechanisms_and_needs?: InferredThoughtItem[]
  credibility_cue_assessment: CredibilityAssessment
  communication_insights: string[]
  per_person_profiles: Record<string, string>
}

export type SessionStatus =
  | 'awaiting_confirmation'
  | 'queued'
  | 'processing'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted'

export interface SessionMetadata {
  session_id: string
  title: string
  source_type: 'video' | 'webcam'
  filename: string
  created_at: string
  status: SessionStatus
  progress: number
  stage_label: string
  error_message?: string | null
  recent_logs?: string[]
  started_at?: string | null
  duration_sec: number
  person_count: number
  micro_expression_count: number
  overall_congruence_score?: number | null
  provider: string
  file_size_mb?: number
  eta_seconds?: number | null
  has_source_video?: boolean
}

export interface DiscoveredFaceCluster {
  cluster_id: string
  suggested_name: string
  sample_count: number
  avg_bbox: BBox
  spatial_hint: string
  thumbnails: string[]
  avg_quality: number
}

export interface SpeakerDiscoveryResult {
  session_id: string
  title: string
  width: number
  height: number
  duration_sec: number
  fps: number
  file_size_mb: number
  preview_frame?: string | null
  suggested_speaker_count: number
  clusters: DiscoveredFaceCluster[]
}

export interface ConfirmedSpeakerGroup {
  display_name: string
  cluster_ids: string[]
  lock_spatial_zone: boolean
}

export interface SessionAnalysisResult {
  session_id: string
  title: string
  source_type: 'video' | 'webcam'
  filename: string
  created_at: string
  duration_sec: number
  fps: number
  analysis_fps: number
  width: number
  height: number
  language: string
  primary_person_id?: string | null
  persons: PersonSummary[]
  utterances: UtteranceAnalysis[]
  micro_expressions: MicroExpressionEvent[]
  frame_overlays: FrameOverlaySample[]
  track_a_baselines?: Record<string, TrackABaseline>
  track_b_events?: TrackBEvent[]
  forensic_findings?: ForensicFinding[]
  inner_monologue_stream?: InnerMonologueEntry[]
  report: DeepReport
  processing_stats: Record<string, unknown>
}

export interface PublicSettings {
  asr_provider: ASRProvider
  vision_verify_mode: VisionVerifyMode
  llm_provider: LLMProvider

  gemini_model: string
  gemini_api_key_set: boolean
  gemini_api_key_masked: string

  dashscope_base_url: string
  dashscope_model: string
  dashscope_asr_model: string
  dashscope_api_key_set: boolean
  dashscope_api_key_masked: string

  doubao_base_url: string
  doubao_model: string
  doubao_api_key_set: boolean
  doubao_api_key_masked: string

  zhipu_base_url: string
  zhipu_model: string
  zhipu_api_key_set: boolean
  zhipu_api_key_masked: string

  deepseek_base_url: string
  deepseek_model: string
  deepseek_api_key_set: boolean
  deepseek_api_key_masked: string

  openai_base_url: string
  openai_model: string
  openai_asr_model: string
  openai_api_key_set: boolean
  openai_api_key_masked: string

  ollama_base_url: string
  ollama_model: string
  mlx_model: string
  whisper_model: string
  analysis_fps: number
  enable_funasr_ser: boolean
  enable_voiceprint_diarization: boolean
  max_faces: number
  live_asr_provider: ASRProvider
  live_llm_provider: LLMProvider
  live_fps: number
  compute_target: ComputeTarget
  colab_gpu_tier: ColabGPUTier
  colab_high_mem: boolean
  colab_vlm_model: string
  colab_auto_stop: boolean
  colab_keep_alive_mode: boolean
  colab_fallback_to_local: boolean
  colab_idle_timeout_minutes: number
  gdrive_auto_backup: boolean
  gdrive_backup_include_video: boolean
  gdrive_backup_dir: string
  track_b_video_enabled: boolean
  track_b_video_fps: number
  forensic_merge_gap_sec: number
  forensic_max_events_per_min: number
  forensic_grid_frames: 6 | 8
  forensic_concurrency: number
  debug_save_artifacts: boolean
  active_prompt_profile_id: string
  neural_au_model: NeuralAUModel
  emotion_model: EmotionModelName
  enable_smirk_3d: boolean
  colab_ultimate_vision: boolean
  save_dense_face_mesh: boolean
}

export interface FaceMeshFace {
  person_id: string
  pts: number[]
}

export interface FaceMeshSample {
  t: number
  faces: FaceMeshFace[]
}

export interface FaceMeshPayload {
  scale: number
  samples: FaceMeshSample[]
}

export interface ColabHunterSnapshot {
  state: 'idle' | 'hunting' | 'prewarming' | 'acquired' | 'stopped' | 'error'
  active: boolean
  target_tier: 'A100' | 'H100'
  high_mem: boolean
  interval_sec: number
  auto_prewarm: boolean
  attempts: number
  elapsed_sec: number
  next_retry_in_sec: number
  last_attempt_at: string
  last_error: string
  acquired_tier: string | null
  acquired_session_name: string | null
  acquired_at: string
  prewarm_done: boolean
  prewarm_status: string
  logs: string[]
}

export interface ColabQueueItem {
  session_id: string
  title: string
  status: SessionStatus
  progress: number
  stage_label: string
  queue_position: number
}

export interface ColabPoolSnapshot {
  state: 'offline' | 'provisioning' | 'busy' | 'idle_warm' | 'releasing'
  active: boolean
  gpu_tier: string | null
  session_name: string | null
  uptime_sec: number
  jobs_completed: number
  current_job_id: string | null
  current_job_title: string | null
  idle_timeout_minutes: number
  idle_seconds_remaining: number | null
  browser_close_countdown_sec: number | null
  connected_clients: number
  release_after_queue: boolean
  keep_alive_mode: boolean
  fallback_to_local: boolean
  last_notice: string
  queue: ColabQueueItem[]
  hunter?: ColabHunterSnapshot
}

export interface ColabStatus {
  installed: boolean
  authenticated: boolean
  version: string
  usage_summary: string
  active_sessions: string[]
  gdrive_ready: boolean
  gdrive_dir: string
  login_command: string
}

export interface LocalCapabilities {
  funasr_installed: boolean
  mlx_vlm_installed: boolean
  ollama_reachable: boolean
  ollama_models: string[]
}

export interface SettingsResponse {
  settings: PublicSettings
  models_status: Record<string, boolean>
  models_ready: boolean
  local_capabilities?: LocalCapabilities
}
