from __future__ import annotations

import asyncio
import importlib.util
from typing import Literal, Optional

import httpx
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ValidationError

from backend.config import (
    ASRProvider,
    ColabGPUTier,
    ComputeTarget,
    EmotionModelName,
    LLMProvider,
    NeuralAUModel,
    RuntimeSettings,
    SECRET_FIELDS,
    VisionVerifyMode,
    load_settings,
    save_settings,
)
from backend.core.llm_reasoner import test_provider_connection
from backend.core.model_manager import MODEL_SPECS, get_model_path, get_optional_models_status
from backend.core.prompt_profiles import (
    decode_profile_share_code,
    delete_prompt_profile,
    encode_profile_share_code,
    get_prompt_profile,
    list_prompt_profiles,
    save_prompt_profile,
    set_active_prompt_profile,
)
from backend.schemas import PromptProfile

router = APIRouter(prefix="/api/settings", tags=["settings"])

CURATED_GEMINI_MODELS: list[dict[str, str]] = [
    {
        "id": "gemini-3.6-flash",
        "label": "Gemini 3.6 Flash · 推荐主力（免费层实测稳快、图文强）",
        "tier": "free_verified",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen · 新一代深度推理（高峰期偶发 503）",
        "tier": "free_verified",
    },
    {
        "id": "gemini-helium",
        "label": "Gemini Helium · 新一代均衡推理（高峰期偶发 503）",
        "tier": "free_verified",
    },
    {
        "id": "gemini-3.8-flash",
        "label": "Gemini 3.8 Flash · 最新 3.x Flash（高峰期偶发 503）",
        "tier": "free_peak",
    },
    {
        "id": "gemini-3.7-flash",
        "label": "Gemini 3.7 Flash · 高效多模态（高峰期偶发 503）",
        "tier": "free_peak",
    },
    {
        "id": "gemini-3.5-flash",
        "label": "Gemini 3.5 Flash · 稳定多模态备选",
        "tier": "free_verified",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash Lite · 极速高配额",
        "tier": "free_verified",
    },
    {
        "id": "gemini-3.1-flash-lite",
        "label": "Gemini 3.1 Flash Lite · 轻量极速兜底",
        "tier": "free_verified",
    },
    {
        "id": "gemini-4-helium",
        "label": "Gemini 4 Helium · 均衡推理（高峰期偶发 503）",
        "tier": "free_peak",
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon · 旗舰推理（付费额度）",
        "tier": "paid",
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon · 高阶推理（付费额度）",
        "tier": "paid",
    },
]


class SettingsUpdateRequest(BaseModel):
    asr_provider: Optional[ASRProvider] = None
    vision_verify_mode: Optional[VisionVerifyMode] = None
    llm_provider: Optional[LLMProvider] = None

    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None

    dashscope_api_key: Optional[str] = None
    dashscope_base_url: Optional[str] = None
    dashscope_model: Optional[str] = None
    dashscope_asr_model: Optional[str] = None

    doubao_api_key: Optional[str] = None
    doubao_base_url: Optional[str] = None
    doubao_model: Optional[str] = None

    zhipu_api_key: Optional[str] = None
    zhipu_base_url: Optional[str] = None
    zhipu_model: Optional[str] = None

    deepseek_api_key: Optional[str] = None
    deepseek_base_url: Optional[str] = None
    deepseek_model: Optional[str] = None

    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_model: Optional[str] = None
    openai_asr_model: Optional[str] = None

    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    mlx_model: Optional[str] = None
    whisper_model: Optional[str] = None
    analysis_fps: Optional[int] = None
    enable_funasr_ser: Optional[bool] = None
    enable_voiceprint_diarization: Optional[bool] = None
    max_faces: Optional[int] = None
    live_asr_provider: Optional[ASRProvider] = None
    live_llm_provider: Optional[LLMProvider] = None
    live_fps: Optional[int] = None
    compute_target: Optional[ComputeTarget] = None
    colab_gpu_tier: Optional[ColabGPUTier] = None
    colab_high_mem: Optional[bool] = None
    colab_vlm_model: Optional[str] = None
    colab_auto_stop: Optional[bool] = None
    colab_keep_alive_mode: Optional[bool] = None
    colab_fallback_to_local: Optional[bool] = None
    colab_idle_timeout_minutes: Optional[int] = None
    gdrive_auto_backup: Optional[bool] = None
    gdrive_backup_include_video: Optional[bool] = None
    gdrive_backup_dir: Optional[str] = None
    track_b_video_enabled: Optional[bool] = None
    track_b_video_fps: Optional[float] = None
    forensic_merge_gap_sec: Optional[float] = None
    forensic_max_events_per_min: Optional[int] = None
    forensic_grid_frames: Optional[Literal[6, 8]] = None
    forensic_concurrency: Optional[int] = None
    debug_save_artifacts: Optional[bool] = None
    active_prompt_profile_id: Optional[str] = None
    neural_au_model: Optional[NeuralAUModel] = None
    emotion_model: Optional[EmotionModelName] = None
    enable_smirk_3d: Optional[bool] = None
    colab_ultimate_vision: Optional[bool] = None
    save_dense_face_mesh: Optional[bool] = None


class SavePromptProfileRequest(BaseModel):
    profile: PromptProfile
    activate: bool = False


class ImportPromptShareCodeRequest(BaseModel):
    code: str
    activate: bool = True


class TestProviderRequest(BaseModel):
    provider: Optional[LLMProvider] = None


def _probe_local_capabilities(cfg: RuntimeSettings) -> dict:
    funasr_ok = importlib.util.find_spec("funasr") is not None
    mlx_ok = importlib.util.find_spec("mlx_vlm") is not None
    ollama_ok = False
    ollama_models: list[str] = []
    try:
        resp = httpx.get(f"{cfg.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            ollama_ok = True
            ollama_models = [
                str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")
            ]
    except Exception:
        pass
    return {
        "funasr_installed": funasr_ok,
        "mlx_vlm_installed": mlx_ok,
        "ollama_reachable": ollama_ok,
        "ollama_models": ollama_models,
    }


@router.get("")
async def get_settings() -> dict:
    cfg = load_settings()
    models_status = {
        name: get_model_path(name).exists() and get_model_path(name).stat().st_size > 10_000
        for name in MODEL_SPECS
    }
    models_status.update(get_optional_models_status())
    caps = await asyncio.to_thread(_probe_local_capabilities, cfg)
    return {
        "settings": cfg.to_public_dict(),
        "models_status": models_status,
        "models_ready": all(models_status.values()),
        "local_capabilities": caps,
    }


@router.put("")
async def update_settings(req: SettingsUpdateRequest) -> dict:
    try:
        cfg = load_settings(strict=True)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    data = cfg.model_dump()
    patch = req.model_dump(exclude_none=True)
    for k, v in patch.items():
        if k in SECRET_FIELDS:
            if v == "__CLEAR__":
                data[k] = ""
            elif str(v).strip():
                data[k] = str(v).strip()
        else:
            data[k] = v
    try:
        updated = save_settings(cfg.model_validate(data))
    except ValidationError as exc:
        fields = ", ".join(str(err["loc"][0]) for err in exc.errors())
        raise HTTPException(422, f"设置参数无效 {fields}") from None
    caps = await asyncio.to_thread(_probe_local_capabilities, updated)
    return {"settings": updated.to_public_dict(), "local_capabilities": caps}


@router.post("/test")
async def test_settings_provider(req: TestProviderRequest) -> dict:
    cfg = load_settings()
    return await asyncio.to_thread(test_provider_connection, cfg, req.provider)


@router.get("/reveal-key")
async def reveal_saved_key(
    provider: str = Query(..., pattern="^(gemini|dashscope|doubao|zhipu|deepseek|openai)$"),
) -> dict:
    cfg = load_settings()
    field_map = {
        "gemini": cfg.gemini_api_key,
        "dashscope": cfg.dashscope_api_key,
        "doubao": cfg.doubao_api_key,
        "zhipu": cfg.zhipu_api_key,
        "deepseek": cfg.deepseek_api_key,
        "openai": cfg.openai_api_key,
    }
    if provider not in field_map:
        raise HTTPException(status_code=400, detail="Invalid provider")
    return {"provider": provider, "api_key": field_map[provider].strip()}


def _list_live_gemini_models(api_key: str) -> list[dict[str, str]]:
    known = {m["id"]: m for m in CURATED_GEMINI_MODELS}
    result: list[dict[str, str]] = list(CURATED_GEMINI_MODELS)
    if not api_key.strip():
        return result
    try:
        from google import genai

        client = genai.Client(api_key=api_key.strip())
        skip_tokens = (
            "embedding",
            "aqa",
            "imagen",
            "veo",
            "tts",
            "live",
            "native-audio",
            "robotics",
            "computer-use",
            "deep-research",
            "image",
            "nano-banana",
            "gemini-2.5",
            "gemini-2.0",
            "gemini-4-argon",
        )
        for m in client.models.list():
            mid = (m.name or "").replace("models/", "")
            if not mid or "gemini" not in mid.lower():
                continue
            if any(tok in mid.lower() for tok in skip_tokens):
                continue
            if mid not in known:
                disp = getattr(m, "display_name", "") or mid
                entry = {"id": mid, "label": f"{disp} ({mid})", "tier": "discovered"}
                known[mid] = entry
                result.append(entry)
    except Exception:
        pass
    return result


@router.get("/gemini-models")
async def get_gemini_models() -> dict:
    cfg = load_settings()
    models = await asyncio.to_thread(_list_live_gemini_models, cfg.gemini_api_key)
    return {"models": models, "current_model": cfg.gemini_model}


# --- Prompt Profile Manager (like game crosshair preset slots!) ---


@router.get("/prompts")
async def get_prompt_profiles() -> dict:
    profiles, active_id = await asyncio.to_thread(list_prompt_profiles)
    return {
        "profiles": [p.model_dump() for p in profiles],
        "active_profile_id": active_id,
    }


@router.post("/prompts")
async def upsert_prompt_profile(req: SavePromptProfileRequest) -> dict:
    saved = await asyncio.to_thread(save_prompt_profile, req.profile, activate=req.activate)
    profiles, active_id = await asyncio.to_thread(list_prompt_profiles)
    return {
        "saved": saved.model_dump(),
        "profiles": [p.model_dump() for p in profiles],
        "active_profile_id": active_id,
    }


@router.post("/prompts/{profile_id}/activate")
async def activate_prompt_profile(profile_id: str) -> dict:
    try:
        active_id = await asyncio.to_thread(set_active_prompt_profile, profile_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from None
    profiles, _ = await asyncio.to_thread(list_prompt_profiles)
    return {
        "active_profile_id": active_id,
        "profiles": [p.model_dump() for p in profiles],
    }


@router.delete("/prompts/{profile_id}")
async def remove_or_reset_prompt_profile(profile_id: str) -> dict:
    profiles, active_id = await asyncio.to_thread(delete_prompt_profile, profile_id)
    return {
        "profiles": [p.model_dump() for p in profiles],
        "active_profile_id": active_id,
    }


@router.get("/prompts/{profile_id}/share-code")
async def export_prompt_share_code(profile_id: str) -> dict:
    prof = await asyncio.to_thread(get_prompt_profile, profile_id)
    return {"profile_id": prof.id, "code": encode_profile_share_code(prof)}


@router.post("/prompts/import-code")
async def import_prompt_share_code(req: ImportPromptShareCodeRequest) -> dict:
    try:
        decoded = decode_profile_share_code(req.code)
    except Exception as exc:
        raise HTTPException(400, f"分享码解析失败: {exc}") from None
    saved = await asyncio.to_thread(save_prompt_profile, decoded, activate=req.activate)
    profiles, active_id = await asyncio.to_thread(list_prompt_profiles)
    return {
        "saved": saved.model_dump(),
        "profiles": [p.model_dump() for p in profiles],
        "active_profile_id": active_id,
    }
