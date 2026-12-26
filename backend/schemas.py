from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from backend.config import ASRProvider, ColabGPUTier, ComputeTarget, LLMProvider, VisionVerifyMode


EMOTION_LABELS = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

AU_LABELS = [
    "AU1",
    "AU2",
    "AU4",
    "AU5",
    "AU6",
    "AU7",
    "AU9",
    "AU10",
    "AU12",
    "AU14",
    "AU15",
    "AU17",
    "AU20",
    "AU23_24",
    "AU45",
]


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class HeadPose(BaseModel):
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


class GazeVector(BaseModel):
    x: float = 0.0
    y: float = 0.0
    aversion_deg: float = 0.0


class EmotionScores(BaseModel):
    scores: dict[str, float] = Field(default_factory=dict)
    dominant: str = "neutral"
    valence: float = 0.0
    arousal: float = 0.0


class DuchenneState(BaseModel):
    is_smiling: bool = False
    duchenne_score: float = 0.0
    label: Literal["none", "genuine_duchenne", "polite_masked", "ambiguous"] = "none"


class FrameFaceOverlay(BaseModel):
    person_id: str
    bbox: BBox
    face_quality: float
    is_frontal: bool
    is_active_speaker: bool = False
    dominant_emotion: str = "neutral"
    emotion_confidence: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0
    duchenne_label: str = "none"
    duchenne_score: float = 0.0
    gaze: GazeVector = Field(default_factory=GazeVector)
    head_pose: HeadPose = Field(default_factory=HeadPose)
    top_aus: list[tuple[str, float]] = Field(default_factory=list)
    stress_score: float = 0.0
    cognitive_load_score: float = 0.0
    landmarks_preview: list[tuple[float, float]] = Field(default_factory=list)


class FrameOverlaySample(BaseModel):
    t: float
    faces: list[FrameFaceOverlay] = Field(default_factory=list)


class MicroExpressionEvent(BaseModel):
    id: str
    person_id: str
    category: str
    label_zh: str
    onset_t: float
    apex_t: float
    offset_t: float
    duration_ms: int
    peak_z_score: float
    primary_aus: list[str]
    au_deltas: dict[str, float] = Field(default_factory=dict)
    intensity: float
    description: str
    onset_crop: Optional[str] = None
    apex_crop: Optional[str] = None
    offset_crop: Optional[str] = None
    grid_crop: Optional[str] = None
    context_crop: Optional[str] = None
    event_type: str = "spike"
    sources: list[str] = Field(default_factory=lambda: ["track_a"])
    top_channels: list[dict[str, Any]] = Field(default_factory=list)
    during_utterance_id: Optional[str] = None
    cloud_vlm_note: Optional[str] = None


class TrackABaseline(BaseModel):
    person_id: str
    frame_count: int = 0
    avg_blink_bpm: float = 15.0
    gaze_aversion_ratio: float = 0.0
    natural_asymmetry: float = 0.0
    head_motion_baseline_dps: float = 0.0
    muscle_variance_p10: float = 0.0
    muscle_variance_median: float = 0.0
    muscle_stats: dict[str, dict[str, float]] = Field(default_factory=dict)


class TrackAEvent(BaseModel):
    event_id: str
    person_id: str
    event_type: Literal["spike", "freeze"]
    timestamp: float
    start_time: float
    end_time: float
    duration_ms: int
    anomaly_score: float
    label_zh: str
    top_channels: list[dict[str, Any]] = Field(default_factory=list)
    description: str = ""


class TrackBEvent(BaseModel):
    event_id: str
    timestamp: float
    start_time: float
    end_time: float
    category: Literal["paralinguistic", "body_language"]
    cue_type: str
    description: str
    severity: float = 1.0
    speaker_hint: Optional[str] = None


class ForensicFinding(BaseModel):
    event_id: str
    person_id: str
    timestamp: float
    start_time: float
    end_time: float
    event_type: str = "spike"
    sources: list[str] = Field(default_factory=lambda: ["track_a"])
    anomaly_score: float = 0.0
    grid_crop: Optional[str] = None
    context_crop: Optional[str] = None
    transcript_window: str = ""
    track_a_summary: str = ""
    track_b_summary: str = ""
    frame_sequence_notes: str = ""
    expression_transition: str = ""
    smile_authenticity: str = ""
    speech_artifact_ruled_out: bool = True
    body_context_note: str = ""
    facs_aus_observed: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    model_name: str = ""
    error: str = ""


class TimelinePoint(BaseModel):
    t: float
    emotions: dict[str, float] = Field(default_factory=dict)
    dominant_emotion: str = "neutral"
    valence: float = 0.0
    arousal: float = 0.0
    stress_score: float = 0.0
    cognitive_load_score: float = 0.0
    blink_rate_bpm: float = 15.0
    gaze_aversion_deg: float = 0.0
    duchenne_score: float = 0.0
    aus: dict[str, float] = Field(default_factory=dict)
    is_speaking: bool = False


class AcousticCue(BaseModel):
    pitch_mean_hz: float = 0.0
    pitch_std_hz: float = 0.0
    pitch_zscore: float = 0.0
    energy_rms: float = 0.0
    energy_zscore: float = 0.0
    speech_rate_cps: float = 0.0
    speech_rate_zscore: float = 0.0
    pre_pause_sec: float = 0.0
    internal_hesitation_ratio: float = 0.0
    filler_words: list[str] = Field(default_factory=list)
    vocal_emotion: str = "neutral"
    vocal_emotion_scores: dict[str, float] = Field(default_factory=dict)
    audio_events: list[str] = Field(default_factory=list)


class ListenerReaction(BaseModel):
    person_id: str
    dominant_emotion: str
    valence: float
    note: str


class UtteranceAnalysis(BaseModel):
    id: str
    index: int
    start_t: float
    end_t: float
    text: str
    language: str = "zh"
    speaker_id: str = "P1"
    speaker_confidence: float = 1.0
    voice_cluster_id: Optional[str] = None
    listener_ids: list[str] = Field(default_factory=list)
    text_sentiment: Literal["positive", "negative", "neutral", "mixed"] = "neutral"
    linguistic_cues: list[str] = Field(default_factory=list)
    acoustic: AcousticCue = Field(default_factory=AcousticCue)
    dominant_face_emotion: str = "neutral"
    mean_valence: float = 0.0
    mean_arousal: float = 0.0
    head_gesture: Literal["none", "nod", "shake", "tilt", "still"] = "none"
    duchenne_label: str = "none"
    micro_expression_ids: list[str] = Field(default_factory=list)
    stress_score: float = 0.0
    cognitive_load_score: float = 0.0
    congruence_score: float = 75.0
    credibility_cue_level: Literal[
        "high_congruence", "moderate_cues", "notable_incongruence"
    ] = "high_congruence"
    evidence_tags: list[str] = Field(default_factory=list)
    inferred_thought: str = ""
    listener_reactions: list[ListenerReaction] = Field(default_factory=list)


class PersonSummary(BaseModel):
    person_id: str
    display_name: str
    avatar_crop: Optional[str] = None
    appearance_ratio: float = 0.0
    speaking_duration_sec: float = 0.0
    utterance_count: int = 0
    frontal_quality_avg: float = 0.0
    dominant_emotions: dict[str, float] = Field(default_factory=dict)
    mean_valence: float = 0.0
    mean_arousal: float = 0.0
    mean_stress: float = 0.0
    peak_stress: float = 0.0
    mean_cognitive_load: float = 0.0
    peak_cognitive_load: float = 0.0
    mean_congruence: float = 75.0
    baseline_blink_bpm: float = 15.0
    smile_stats: dict[str, int] = Field(
        default_factory=lambda: {"genuine": 0, "polite_masked": 0, "total": 0}
    )
    micro_expression_count: int = 0
    timeline: list[TimelinePoint] = Field(default_factory=list)


class InferredThoughtItem(BaseModel):
    title: str
    detail: str
    timestamps: list[float] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class CredibilityCueMoment(BaseModel):
    timestamp: float
    person_id: str = "P1"
    label: str
    evidence: str


class CredibilityAssessment(BaseModel):
    summary: str
    key_incongruence_moments: list[CredibilityCueMoment] = Field(default_factory=list)
    high_congruence_moments: list[CredibilityCueMoment] = Field(default_factory=list)
    benign_alternatives: list[str] = Field(default_factory=list)


class InnerMonologueEntry(BaseModel):
    id: str
    person_id: str = "P1"
    timestamp: float
    start_t: float
    end_t: float
    utterance_id: Optional[str] = None
    inner_thought: str
    trigger_cue: str = ""
    psychological_shift: str = ""
    confidence: Literal["high", "medium", "low"] = "medium"


class PromptProfile(BaseModel):
    id: str
    name: str
    description: str = ""
    builtin: bool = False
    track_b_prompt: str = ""
    step3_forensic_prompt: str = ""
    step4_mind_reader_prompt: str = ""


class DeepReport(BaseModel):
    provider: str = "heuristic"
    model_name: str = "AffectLens Quantitative Behavioral Engine v1"
    generated_at: str = ""
    disclaimer: str = (
        "科学说明：本报告基于面部动作单元（FACS/AU）、微表情、视线姿态、声学韵律与文本语义的多模态量化线索生成，"
        "用于评估言行一致性、紧张度与认知负荷，不构成司法或医学意义上的绝对测谎结论。压力、镜头焦虑或表达习惯同样可能触发部分信号。"
    )
    overall_congruence_score: float = 75.0
    overall_stress_score: float = 25.0
    overall_cognitive_load: float = 25.0
    emotional_arc_summary: str = ""
    inner_monologue_summary: str = ""
    inferred_thoughts_and_subtext: list[InferredThoughtItem] = Field(default_factory=list)
    defense_mechanisms_and_needs: list[InferredThoughtItem] = Field(default_factory=list)
    credibility_cue_assessment: CredibilityAssessment = Field(
        default_factory=lambda: CredibilityAssessment(summary="")
    )
    communication_insights: list[str] = Field(default_factory=list)
    per_person_profiles: dict[str, str] = Field(default_factory=dict)


class SessionMetadata(BaseModel):
    session_id: str
    title: str
    source_type: Literal["video", "webcam"] = "video"
    filename: str
    created_at: str
    status: Literal[
        "awaiting_confirmation",
        "queued",
        "processing",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    ] = "queued"
    progress: float = 0.0
    stage_label: str = "等待处理"
    error_message: Optional[str] = None
    recent_logs: list[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    duration_sec: float = 0.0
    person_count: int = 0
    micro_expression_count: int = 0
    overall_congruence_score: Optional[float] = None
    provider: str = "heuristic"
    file_size_mb: float = 0.0
    eta_seconds: Optional[float] = None
    has_source_video: bool = True


class DiscoveredFaceCluster(BaseModel):
    cluster_id: str
    suggested_name: str
    sample_count: int
    avg_bbox: BBox
    spatial_hint: str
    thumbnails: list[str] = Field(default_factory=list)
    avg_quality: float = 0.7


class SpeakerDiscoveryResult(BaseModel):
    session_id: str
    title: str
    width: int
    height: int
    duration_sec: float
    fps: float
    file_size_mb: float
    preview_frame: Optional[str] = None
    suggested_speaker_count: int = 1
    clusters: list[DiscoveredFaceCluster] = Field(default_factory=list)


class ConfirmedSpeakerGroup(BaseModel):
    display_name: str
    cluster_ids: list[str] = Field(default_factory=list)
    lock_spatial_zone: bool = True


class StartConfirmedSessionRequest(BaseModel):
    confirmed_speakers: list[ConfirmedSpeakerGroup] = Field(default_factory=list, max_length=12)
    expected_speaker_count: Optional[int] = Field(default=None, ge=1, le=12)
    compute_target: Optional[ComputeTarget] = None
    colab_gpu_tier: Optional[ColabGPUTier] = None
    colab_vlm_model: Optional[str] = None
    gdrive_auto_backup: Optional[bool] = None
    asr_provider: Optional[ASRProvider] = None
    vision_verify_mode: Optional[VisionVerifyMode] = None
    llm_provider: Optional[LLMProvider] = None
    analysis_fps: Optional[int] = None
    focus_context: str = Field(default="", max_length=8000)


class MergeSpeakersRequest(BaseModel):
    groups: list[ConfirmedSpeakerGroup]
    reanalyze_llm: bool = False


class UpdateUtteranceSpeakerRequest(BaseModel):
    speaker_id: str


class RetrySessionRequest(BaseModel):
    compute_target: Optional[ComputeTarget] = None
    colab_gpu_tier: Optional[ColabGPUTier] = None
    colab_vlm_model: Optional[str] = None
    provider: Optional[LLMProvider] = None
    asr_provider: Optional[ASRProvider] = None
    vision_verify_mode: Optional[VisionVerifyMode] = None
    analysis_fps: Optional[int] = None
    focus_context: str = Field(default="", max_length=8000)


class SessionAnalysisResult(BaseModel):
    session_id: str
    title: str
    source_type: Literal["video", "webcam"] = "video"
    filename: str
    created_at: str
    duration_sec: float
    fps: float
    analysis_fps: float
    width: int
    height: int
    language: str = "zh"
    primary_person_id: Optional[str] = None
    persons: list[PersonSummary] = Field(default_factory=list)
    utterances: list[UtteranceAnalysis] = Field(default_factory=list)
    micro_expressions: list[MicroExpressionEvent] = Field(default_factory=list)
    frame_overlays: list[FrameOverlaySample] = Field(default_factory=list)
    track_a_baselines: dict[str, TrackABaseline] = Field(default_factory=dict)
    track_b_events: list[TrackBEvent] = Field(default_factory=list)
    forensic_findings: list[ForensicFinding] = Field(default_factory=list)
    inner_monologue_stream: list[InnerMonologueEntry] = Field(default_factory=list)
    report: DeepReport = Field(default_factory=DeepReport)
    processing_stats: dict[str, Any] = Field(default_factory=dict)


class ReanalyzeRequest(BaseModel):
    provider: Optional[LLMProvider] = None
    focus_context: str = Field(default="", max_length=8000)
    prompt_profile_id: Optional[str] = None
