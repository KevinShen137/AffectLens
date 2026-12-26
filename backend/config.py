from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = Path(os.getenv("AFFECTLENS_MODELS_DIR", "") or str(DATA_DIR / "models"))
SESSIONS_DIR = DATA_DIR / "sessions"
SETTINGS_FILE = DATA_DIR / "runtime_settings.json"

for _d in (DATA_DIR, MODELS_DIR, SESSIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


LLMProvider = Literal[
    "heuristic",
    "gemini",
    "dashscope",
    "doubao",
    "zhipu",
    "deepseek",
    "openai_compatible",
    "ollama",
    "mlx",
]
ASRProvider = Literal["local", "gemini", "dashscope", "openai_compatible"]
ComputeTarget = Literal["local", "colab"]
ColabGPUTier = Literal["A100", "L4", "H100"]
NeuralAUModel = Literal["off", "swin_tiny_stage2", "resnet50_stage2", "swin_base_stage1"]
EmotionModelName = Literal["enet_b2_hybrid", "mobilevit_va_mtl", "enet_b0_8_va_mtl"]
VisionVerifyMode = Literal[
    "local",
    "cloud_vlm",
    "doubao",
    "dashscope",
    "gemini",
    "zhipu",
    "openai_compatible",
]

SECRET_FIELDS = (
    "gemini_api_key",
    "dashscope_api_key",
    "doubao_api_key",
    "zhipu_api_key",
    "deepseek_api_key",
    "openai_api_key",
)


class RuntimeSettings(BaseModel):
    # Stage-by-stage Local vs Cloud switches
    asr_provider: ASRProvider = Field(default="local")
    vision_verify_mode: VisionVerifyMode = Field(default="local")
    llm_provider: LLMProvider = Field(
        default_factory=lambda: os.getenv("AFFECTLENS_LLM_PROVIDER", "heuristic")  # type: ignore[arg-type]
    )

    # 1. Google Gemini
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("AFFECTLENS_GEMINI_MODEL", "gemini-3.6-flash")
    )

    # 2. 阿里云百炼 DashScope (通义千问 Qwen4-Max / Qwen3-VL / Qwen3.8-Omni)
    dashscope_api_key: str = Field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    dashscope_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    dashscope_model: str = Field(default="qwen4-max")
    dashscope_asr_model: str = Field(default="qwen3.8-omni-flash")

    # 3. 字节火山方舟 豆包 (Volcengine Ark · Doubao-Seed 2.1 Vision)
    doubao_api_key: str = Field(default_factory=lambda: os.getenv("ARK_API_KEY", ""))
    doubao_base_url: str = Field(default="https://ark.cn-beijing.volces.com/api/v3")
    doubao_model: str = Field(default="doubao-seed-2.1-pro")

    # 4. 智谱清言 BigModel (GLM-5.4 / GLM-5.3-Flash)
    zhipu_api_key: str = Field(default_factory=lambda: os.getenv("ZHIPU_API_KEY", ""))
    zhipu_base_url: str = Field(default="https://open.bigmodel.cn/api/paas/v4")
    zhipu_model: str = Field(default="glm-5.4")

    # 5. DeepSeek 深度求索 (DeepSeek-V4-Pro / DeepSeek-V4.1-Flash)
    deepseek_api_key: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = Field(default="https://api.deepseek.com/v1")
    deepseek_model: str = Field(default="deepseek-v4-pro")

    # 6. OpenAI / 硅基流动 / OpenRouter / 自定义兼容接口
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = Field(
        default_factory=lambda: os.getenv(
            "AFFECTLENS_OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
    )
    openai_model: str = Field(
        default_factory=lambda: os.getenv("AFFECTLENS_OPENAI_MODEL", "gpt-4o")
    )
    openai_asr_model: str = Field(default="whisper-1")

    # 7. 本地最强模型 (已清理多余小模型，只保留最强版)
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv(
            "AFFECTLENS_OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        )
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("AFFECTLENS_OLLAMA_MODEL", "qwen2.5vl:7b")
    )
    mlx_model: str = Field(
        default_factory=lambda: os.getenv(
            "AFFECTLENS_MLX_MODEL", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
        )
    )
    whisper_model: str = Field(
        default_factory=lambda: os.getenv("AFFECTLENS_WHISPER_MODEL", "large-v3-turbo")
    )
    analysis_fps: int = Field(
        default_factory=lambda: int(os.getenv("AFFECTLENS_ANALYSIS_FPS", "15")),
        ge=5,
        le=30,
    )
    enable_funasr_ser: bool = True
    enable_voiceprint_diarization: bool = True
    max_faces: int = Field(default=6, ge=1, le=12)

    # 8. 实时摄像头独立配置（与视频分析台完全解耦，专注低延迟与防冲突）
    live_asr_provider: ASRProvider = Field(default="local")
    live_llm_provider: LLMProvider = Field(default="heuristic")
    live_fps: int = Field(default=10, ge=3, le=15)

    # 9. Google Colab Pro GPU 暖机排队池 & Google 云盘自动归档配置
    compute_target: ComputeTarget = Field(default="local")
    colab_gpu_tier: ColabGPUTier = Field(default="A100")
    colab_high_mem: bool = True
    colab_vlm_model: str = Field(default="auto")  # auto | Qwen/Qwen2.5-VL-32B-Instruct | Qwen/Qwen3-VL-8B-Instruct | Qwen/Qwen2.5-VL-72B-Instruct-AWQ | use_stage3_api
    colab_auto_stop: bool = True
    colab_keep_alive_mode: bool = Field(default=True)  # 多任务暖机复用，手动释放 + 闲置30分钟/关网页自动释放
    colab_fallback_to_local: bool = Field(default=True)  # 申请不到 A100/H100 时自动转本机运行，绝不降级 T4
    colab_idle_timeout_minutes: int = Field(default=30, ge=5, le=120)
    gdrive_auto_backup: bool = True
    gdrive_backup_include_video: bool = False
    gdrive_backup_dir: str = Field(default="")  # Empty = auto-detect ~/Library/CloudStorage/GoogleDrive-*/My Drive/AffectLens_Archive

    # 10. A/B 双路异常触发 + 2×3 高清网格法医精核 + 统一 0.1s 时间轴推理配置
    track_b_video_enabled: bool = Field(default=True)
    track_b_video_fps: float = Field(default=0.5, ge=0.25, le=2.0)
    forensic_merge_gap_sec: float = Field(default=1.5, ge=0.5, le=5.0)
    forensic_max_events_per_min: int = Field(default=7, ge=2, le=15)
    forensic_grid_frames: Literal[6, 8] = Field(default=6)
    forensic_concurrency: int = Field(default=6, ge=1, le=12)
    debug_save_artifacts: bool = Field(default=False)
    active_prompt_profile_id: str = Field(default="mind_reader_pro")

    # 11. 像素级 41-AU 神经 FACS + 升级情绪分类 + SMIRK 3D 表情 + 478 点全脸网格
    neural_au_model: NeuralAUModel = Field(default="swin_tiny_stage2")
    emotion_model: EmotionModelName = Field(default="enet_b2_hybrid")
    enable_smirk_3d: bool = Field(default=False)
    colab_ultimate_vision: bool = Field(default=True)  # Colab A100 自动满配 OpenGraphAU Swin-Base + SMIRK 3D
    save_dense_face_mesh: bool = Field(default=True)

    def to_public_dict(self) -> dict:
        data = self.model_dump()
        for field in SECRET_FIELDS:
            raw = str(getattr(self, field, "") or "")
            data[f"{field}_set"] = bool(raw.strip())
            data[f"{field}_masked"] = _mask_secret(raw)
            data.pop(field, None)
        return data


def _mask_secret(value: str) -> str:
    val = value.strip()
    if not val:
        return ""
    if len(val) <= 10:
        return "*" * len(val)
    return f"{val[:8]}••••••••{val[-4:]}"


def load_settings(*, strict: bool = False) -> RuntimeSettings:
    base = RuntimeSettings()
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            merged = base.model_dump()
            for key, value in raw.items():
                if key in merged and value is not None:
                    if key in SECRET_FIELDS and not str(value).strip():
                        continue
                    merged[key] = value
            # Migrate pruned whisper / mlx models and dropped T4 tier cleanly
            if merged.get("whisper_model") in ("tiny", "base", "small", "medium"):
                merged["whisper_model"] = "large-v3-turbo"
            if str(merged.get("mlx_model", "")).endswith("3B-Instruct-4bit"):
                merged["mlx_model"] = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
            if str(merged.get("colab_gpu_tier", "")).upper() == "T4":
                merged["colab_gpu_tier"] = "A100"
            return RuntimeSettings(**merged)
        except Exception:
            if strict:
                raise ValueError("配置文件读取失败，已阻止覆盖现有配置") from None
            return base
    return base


def safe_error(exc: Exception, settings: RuntimeSettings) -> str:
    message = str(exc)
    for field in SECRET_FIELDS:
        secret = getattr(settings, field).strip()
        if secret:
            message = message.replace(secret, "[redacted]")
    return message[:600]


def save_settings(settings: RuntimeSettings) -> RuntimeSettings:
    with tempfile.NamedTemporaryFile(dir=SETTINGS_FILE.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(settings.model_dump_json(indent=2))
            f.close()
            tmp.replace(SETTINGS_FILE)
        finally:
            tmp.unlink(missing_ok=True)
    return settings
