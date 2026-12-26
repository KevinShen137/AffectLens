from __future__ import annotations

import base64
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from backend.config import MODELS_DIR, RuntimeSettings, load_settings, safe_error
from backend.schemas import AcousticCue, TrackBEvent

logger = logging.getLogger("affectlens.audio")

_MODELSCOPE_WHISPER_REPOS: dict[str, str] = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "large-v3": "Systran/faster-whisper-large-v3",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
}

_CHINESE_FILLERS = [
    "嗯", "呃", "啊", "那个", "那個", "就是", "然后", "然後", "其实", "其實",
    "说实话", "說實話", "老实说", "老實說", "老实讲", "老實講", "怎么说呢", "怎麼說呢", "反正",
]
_ENGLISH_FILLERS = [
    "uh", "um", "erm", "hmm", "like", "you know", "honestly", "to be honest", "actually", "basically", "well",
]


@dataclass
class RawUtterance:
    index: int
    start_t: float
    end_t: float
    text: str
    language: str
    words: list[dict] = field(default_factory=list)
    acoustic: AcousticCue = field(default_factory=AcousticCue)
    voice_cluster_id: Optional[str] = None
    chunk_index: int = 0


@dataclass
class AudioAnalysisResult:
    has_audio: bool
    language: str
    utterances: list[RawUtterance]
    acoustic_stress_timeline: list[tuple[float, float]]  # (t, stress_0_1)
    voice_activity_intervals: list[tuple[float, float]]
    ser_backend: str = "prosody"
    asr_backend: str = "local_whisper"
    inference_devices: dict[str, str] = field(default_factory=dict)
    track_b_events: list[TrackBEvent] = field(default_factory=list)
    track_b_multimodal_used: bool = False
    voiceprint_aligned: bool = False


def extract_audio_wav(video_path: Path, wav_path: Path) -> Optional[Path]:
    """Extract 16kHz mono PCM WAV via ffmpeg. Returns None if video has no audio track."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1024:
        logger.info("No usable audio stream found in %s (ffmpeg rc=%d)", video_path.name, proc.returncode)
        return None
    return wav_path


def _find_fillers(text: str) -> list[str]:
    found: list[str] = []
    lower = text.lower()
    for w in _CHINESE_FILLERS:
        if w in text:
            found.append(w)
    for w in _ENGLISH_FILLERS:
        if re.search(rf"\b{re.escape(w)}\b", lower):
            found.append(w)
    return found


def _effective_char_count(text: str) -> float:
    zh_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_words = len(re.findall(r"[A-Za-z]+", text))
    return float(zh_chars + en_words * 2.5)


def _prosody_vocal_emotion(
    pitch_z: float, energy_z: float, rate_z: float, pitch_std: float
) -> tuple[str, dict[str, float]]:
    scores = {
        "neutral": 0.45,
        "happy": max(0.05, 0.25 + 0.18 * pitch_z + 0.15 * energy_z + 0.10 * rate_z),
        "angry": max(0.05, 0.15 + 0.28 * energy_z + 0.20 * max(0.0, pitch_z) + 0.12 * rate_z),
        "tense_fearful": max(0.05, 0.15 + 0.26 * max(0.0, pitch_z) + 0.005 * max(0.0, pitch_std - 25.0) - 0.10 * rate_z),
        "sad": max(0.05, 0.15 - 0.22 * energy_z - 0.18 * pitch_z - 0.15 * rate_z),
    }
    total = sum(scores.values()) + 1e-8
    probs = {k: round(v / total, 4) for k, v in scores.items()}
    dom = max(probs, key=probs.get)  # type: ignore[arg-type]
    return dom, probs


def _split_words_into_dialogue_turns(
    seg_start: float,
    seg_end: float,
    seg_text: str,
    words: list[dict],
    pause_split_sec: float = 0.45,
    max_turn_sec: float = 8.5,
) -> list[tuple[float, float, str, list[dict]]]:
    """
    Split long Whisper segments on pauses (>= 0.45s), sentence-ending punctuation,
    or max_turn_sec so fast back-and-forth dialogue between 2 speakers is NEVER
    glued into a single 25-second block.
    """
    if not words or (seg_end - seg_start <= 1.8 and len(seg_text) <= 12):
        return [(round(seg_start, 3), round(seg_end, 3), seg_text.strip(), words)]

    turns: list[tuple[float, float, str, list[dict]]] = []
    cur_words: list[dict] = []

    def _flush() -> None:
        if not cur_words:
            return
        txt = "".join(w["word"] for w in cur_words).strip()
        if not txt:
            cur_words.clear()
            return
        s_t = round(float(cur_words[0]["start"]), 3)
        e_t = round(float(cur_words[-1]["end"]), 3)
        if e_t <= s_t:
            e_t = round(s_t + 0.2, 3)
        turns.append((s_t, e_t, txt, list(cur_words)))
        cur_words.clear()

    for idx, w in enumerate(words):
        if cur_words:
            gap = float(w["start"]) - float(cur_words[-1]["end"])
            cur_dur = float(cur_words[-1]["end"]) - float(cur_words[0]["start"])
            prev_word_txt = str(cur_words[-1]["word"]).strip()
            ends_punct = bool(re.search(r"[。！？!?]$", prev_word_txt))
            if (gap >= pause_split_sec and cur_dur >= 0.75) or (
                ends_punct and cur_dur >= 1.2
            ) or (cur_dur >= max_turn_sec and gap >= 0.15):
                _flush()
        cur_words.append(w)
    _flush()

    return turns if turns else [(round(seg_start, 3), round(seg_end, 3), seg_text.strip(), words)]


def _pitch_track(y, sr, hop=512, batch_size=2048):
    # Compute the same centered windows in bounded batches. A one-hour
    # 16 kHz waveform otherwise builds a huge temporary YIN FFT matrix.
    width = 2048
    count = 1 + len(y) // hop
    batches = []
    for start in range(0, count, batch_size):
        end = min(count, start + batch_size)
        left = start * hop - width // 2
        right = (end - 1) * hop + width // 2
        samples = y[max(left, 0):right]
        if left < 0 or right > len(y):
            samples = np.pad(samples, (max(0, -left), max(0, right - len(y))))
        batches.append(librosa.yin(samples, fmin=65, fmax=450, sr=sr,
                                   frame_length=width, hop_length=hop, center=False))
    return np.concatenate(batches)


def _extract_json_array_or_obj(text: str) -> list[dict]:
    utts, _ = _parse_dashscope_chunk_json(text)
    return utts


def _parse_dashscope_chunk_json(text: str) -> tuple[list[dict], list[dict]]:
    """Parse either a legacy JSON utterance array OR a dual-output {utterances, track_b_events} object."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)], []
    if isinstance(parsed, dict):
        utts: list[dict] = []
        for k in ("utterances", "segments", "turns", "items"):
            if isinstance(parsed.get(k), list):
                utts = [x for x in parsed[k] if isinstance(x, dict)]
                break
        tb_raw = parsed.get("track_b_events") or parsed.get("anomalies") or []
        tb = [x for x in tb_raw if isinstance(x, dict)] if isinstance(tb_raw, list) else []
        return utts, tb
    return [], []


def _sample_chunk_video_frames(
    video_path: Path,
    offset_s: float,
    seg_dur: float,
    fps: float = 0.5,
    max_side: int = 448,
    max_frames: int = 28,
) -> list[tuple[float, str]]:
    """Stream-seek low-FPS frames for a single Track B chunk (never loads whole video into RAM)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    out: list[tuple[float, str]] = []
    try:
        step = max(0.5, 1.0 / max(0.2, fps))
        rel_t = 0.25
        while rel_t < seg_dur and len(out) < max_frames:
            abs_ms = (offset_s + rel_t) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                scale = min(1.0, float(max_side) / max(1, max(h, w)))
                if scale < 1.0:
                    frame = cv2.resize(
                        frame,
                        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                enc_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
                if enc_ok:
                    out.append((round(rel_t, 2), base64.b64encode(buf.tobytes()).decode("ascii")))
            rel_t += step
    finally:
        cap.release()
    return out


class AudioAnalyzer:
    """
    Full-pipeline Local + Cloud ASR, Neural Voiceprint Diarization (FunASR CAM++),
    Acoustic Prosody (librosa), and Speech Emotion Recognition (FunASR SenseVoiceSmall).
    """

    _whisper_cache: dict[str, object] = {}
    _whisper_lock: threading.Lock = threading.Lock()
    _funasr_model: object = None
    _funasr_checked: bool = False
    _campp_model: object = None
    _campp_checked: bool = False

    def __init__(
        self,
        whisper_model_size: str = "large-v3-turbo",
        enable_funasr_ser: bool = True,
        enable_voiceprint: bool = True,
        asr_provider: str = "local",
        settings: Optional[RuntimeSettings] = None,
    ) -> None:
        self.whisper_model_size = whisper_model_size
        self.enable_funasr_ser = enable_funasr_ser
        self.enable_voiceprint = enable_voiceprint
        self.asr_provider = asr_provider or "local"
        self.settings = settings or load_settings()
        self.inference_devices: dict[str, str] = {}

    def _resolve_whisper_model_source(self) -> str:
        size = self.whisper_model_size.strip() or "large-v3-turbo"
        local_dir = MODELS_DIR / f"faster-whisper-{size}"
        if (local_dir / "model.bin").exists():
            return str(local_dir)
        # Prefer best cached local large-v3-turbo if requested pruned size is absent
        best_dir = MODELS_DIR / "faster-whisper-large-v3-turbo"
        if (best_dir / "model.bin").exists():
            return str(best_dir)
        ms_repo = _MODELSCOPE_WHISPER_REPOS.get(size)
        if os.environ.get("AFFECTLENS_CUDA_AUDIO") == "1":
            return size  # Reuse the HF snapshot downloaded by the CUDA child
        if ms_repo is not None:
            try:
                from modelscope.hub.snapshot_download import snapshot_download

                logger.info("Downloading faster-whisper '%s' via ModelScope (%s)...", size, ms_repo)
                snapshot_download(ms_repo, local_dir=str(local_dir))
                if (local_dir / "model.bin").exists():
                    return str(local_dir)
            except Exception as exc:
                logger.warning("ModelScope whisper download skipped (%s), falling back to HF.", exc)
        return size

    def _get_whisper(self):
        key = self.whisper_model_size or "large-v3-turbo"
        if key not in self._whisper_cache:
            from faster_whisper import WhisperModel

            model_src = self._resolve_whisper_model_source()
            logger.info("Loading faster-whisper model '%s' from %s (cpu, int8)...", key, model_src)
            self._whisper_cache[key] = WhisperModel(
                model_src,
                device="cpu",
                compute_type="int8",
                cpu_threads=6,
            )
        return self._whisper_cache[key]

    def _transcribe_video(self, audio: np.ndarray, cancel_event=None):
        # The CUDA child owns CTranslate2 and its CUDA 12 libraries. Even a
        # native abort leaves this process (and Colab's PyTorch) intact.
        if os.environ.get("AFFECTLENS_CUDA_WHISPER") == "1":
            from backend.core.colab_worker import transcribe_cuda
            try:
                output = transcribe_cuda(self.whisper_model_size, audio)
                self.inference_devices["whisper"] = "cuda/float16"
                return output
            except Exception as exc:
                logger.warning("CUDA Whisper failed (%s), restarting complete audio on CPU/int8", exc)
        self.inference_devices["whisper"] = "cpu/int8"
        with self._whisper_lock:
            segments, info = self._get_whisper().transcribe(
                audio, beam_size=3, vad_filter=True, word_timestamps=True,
                condition_on_previous_text=True,
            )
            result = []
            for segment in segments:
                if cancel_event is not None and cancel_event.is_set():
                    break
                result.append(segment)
            return result, info.language or "zh"

    def _speech_model(self, kind: str, *, cpu_only=False):
        attr = f"_{kind}_model"
        checked = f"_{kind}_checked"
        if not cpu_only and getattr(self, checked):
            return getattr(self, attr)
        setattr(self, checked, True)
        setattr(self, attr, None)
        self.inference_devices[kind] = "unavailable"
        options = (dict(model="iic/SenseVoiceSmall", vad_model="fsmn-vad")
                   if kind == "funasr" else dict(model="iic/speech_campplus_sv_zh-cn_16k-common"))
        cuda = not cpu_only and os.environ.get("AFFECTLENS_CUDA_AUDIO") == "1"
        for device in (("cuda:0", "cpu") if cuda else ("cpu",)):
            try:
                from funasr import AutoModel
                snapshot = os.environ.get("AFFECTLENS_SENSEVOICE_HF")
                if kind == "funasr" and snapshot:
                    try:
                        model = AutoModel(model=snapshot, vad_model="fsmn-vad", device=device, disable_update=True)
                    except Exception:
                        logger.warning("SenseVoice HF load failed, trying ModelScope")
                        model = AutoModel(**options, device=device, disable_update=True)
                else:
                    model = AutoModel(**options, device=device, disable_update=True)
                setattr(self, attr, model)
                self.inference_devices[kind] = device
                return model
            except Exception as exc:
                logger.warning("%s unavailable on %s: %s", kind, device, exc)
        return None

    def _speech_generate(self, kind: str, **kwargs):
        model = self._speech_model(kind)
        if model is None:
            return []
        try:
            return model.generate(**kwargs)
        except Exception as exc:
            if self.inference_devices[kind] == "cpu":
                raise
            logger.warning("%s inference failed on CUDA (%s), switching to CPU", kind, exc)
        del model
        model = self._speech_model(kind, cpu_only=True)
        return model.generate(**kwargs) if model is not None else []

    def _get_funasr_ser(self):
        return self._speech_model("funasr") if self.enable_funasr_ser else None

    def _get_campp(self):
        return self._speech_model("campp") if self.enable_voiceprint else None

    def _transcribe_cloud_gemini(
        self,
        wav_path: Path,
        duration: float,
        expected_speakers: Optional[int],
        speaker_names: list[str],
        progress_cb: Optional[Callable[[float, str], None]],
        cancel_event: Optional[threading.Event],
    ) -> tuple[list[RawUtterance], str]:
        if not self.settings.gemini_api_key.strip():
            raise ValueError("未配置 Gemini API Key，无法启用云端 Gemini 语音转写")
        from google import genai
        from google.genai import types
        from backend.core.llm_reasoner import _GEMINI_FALLBACK_CHAIN

        client = genai.Client(api_key=self.settings.gemini_api_key.strip(), http_options=types.HttpOptions(timeout=120000))
        primary = self.settings.gemini_model.strip() or "gemini-3.6-flash"
        candidates = [primary] + [m for m in _GEMINI_FALLBACK_CHAIN if m != primary]

        chunk_sec = 150.0  # 2.5 min per chunk keeps timestamps super accurate
        n_chunks = max(1, int(np.ceil(duration / chunk_sec)))
        all_utts: list[RawUtterance] = []
        idx_counter = 1

        spk_hint = (
            f"本音频共有 {expected_speakers} 位说话人（标签用 V1..V{expected_speakers} 表示"
            + (f"，参考名称：{', '.join(speaker_names)}" if speaker_names else "")
            + "），请严格区分每次轮换的说话人，千万不要把两个人的对话合并成同一句！"
            if expected_speakers and expected_speakers >= 2
            else "如果音频中有多位说话人，请用 V1、V2 等区分说话人并在换人时立即切分新句子。"
        )

        with tempfile.TemporaryDirectory(prefix="affectlens_gasr_") as tmpd:
            for ci in range(n_chunks):
                if cancel_event is not None and cancel_event.is_set():
                    return [], "zh"
                offset_s = ci * chunk_sec
                seg_dur = min(chunk_sec, duration - offset_s)
                if seg_dur < 0.3:
                    continue
                if progress_cb:
                    progress_cb(
                        round(12.0 + 5.5 * (ci / n_chunks), 1),
                        f"正在调用云端 Gemini 原生音频转写与说话人分离（片段 {ci + 1}/{n_chunks}）...",
                    )
                mp3_path = Path(tmpd) / f"chunk_{ci}.mp3"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{offset_s:.2f}",
                        "-t",
                        f"{seg_dur:.2f}",
                        "-i",
                        str(wav_path),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-b:a",
                        "48k",
                        str(mp3_path),
                    ],
                    capture_output=True,
                    check=True,
                )
                audio_bytes = mp3_path.read_bytes()
                prompt = (
                    f"请精准逐句转写这段时长 {seg_dur:.1f} 秒的语音（保留自然中文简体/英文口语原话，修正同音错字）。\n"
                    f"{spk_hint}\n"
                    "每条发言控制在自然单句（通常 1~8 秒），严格输出 JSON 数组，每项字段：\n"
                    '{"start": 0.0, "end": 2.4, "speaker": "V1", "text": "原话文本", "vocal_emotion": "neutral|happy|angry|sad|tense_fearful|surprised", "events": ["笑声"]}\n'
                    "时间 start/end 是相对于本片段开头的秒数（0.0 到 "
                    f"{seg_dur:.1f}）。只输出 JSON，不要解释。"
                )

                raw_text = ""
                last_err: Optional[Exception] = None
                for m_idx, mname in enumerate(candidates):
                    try:
                        resp = client.models.generate_content(
                            model=mname,
                            contents=[
                                prompt,
                                types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                            ],
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.1,
                            ),
                        )
                        raw_text = resp.text or ""
                        break
                    except Exception as exc:
                        last_err = exc
                        if any(c in str(exc) for c in ("503", "UNAVAILABLE", "404", "NOT_FOUND")) and m_idx < len(candidates) - 1:
                            continue
                        raise
                if not raw_text and last_err is not None:
                    raise last_err

                items = _extract_json_array_or_obj(raw_text)
                for item in items:
                    txt = str(item.get("text", "")).strip()
                    if not txt:
                        continue
                    s_t = round(offset_s + max(0.0, min(seg_dur, float(item.get("start", 0.0)))), 3)
                    e_t = round(offset_s + max(0.0, min(seg_dur, float(item.get("end", s_t - offset_s + 1.0)))), 3)
                    if e_t <= s_t:
                        e_t = round(s_t + 0.4, 3)
                    spk = str(item.get("speaker", "V1")).strip() or "V1"
                    v_emo = str(item.get("vocal_emotion", "neutral")).strip() or "neutral"
                    evs = [str(e) for e in (item.get("events") or []) if str(e).strip()]
                    all_utts.append(
                        RawUtterance(
                            index=idx_counter,
                            start_t=s_t,
                            end_t=e_t,
                            text=txt,
                            language="zh",
                            voice_cluster_id=spk,
                            chunk_index=ci,
                            acoustic=AcousticCue(vocal_emotion=v_emo, audio_events=evs),
                        )
                    )
                    idx_counter += 1

        return all_utts, "zh"

    def _transcribe_cloud_dashscope(
        self,
        wav_path: Path,
        duration: float,
        expected_speakers: Optional[int],
        speaker_names: list[str],
        progress_cb: Optional[Callable[[float, str], None]],
        cancel_event: Optional[threading.Event],
        video_path: Optional[Path] = None,
        track_b_prompt: str = "",
    ) -> tuple[list[RawUtterance], str, list[TrackBEvent], bool]:
        """Call Alibaba DashScope Qwen3.8-Omni-Flash / Qwen-Audio via OpenAI-compatible chat endpoint.
        When `video_path` is provided and `track_b_video_enabled` is True, sends audio + low-FPS
        sampled video frames (default 0.5 FPS in 45s chunks) to simultaneously capture:
          1. Timestamped utterances & speaker diarization
          2. Structured `track_b_events` (paralinguistic voice anomalies + body/self-soothing cues)
        Automatically falls back to pure-audio mode if any multimodal chunk fails!
        """
        if not self.settings.dashscope_api_key.strip():
            raise ValueError("未配置阿里云百炼 DASHSCOPE_API_KEY")
        from openai import OpenAI

        client = OpenAI(
            api_key=self.settings.dashscope_api_key.strip(),
            base_url=self.settings.dashscope_base_url.strip(),
            timeout=160.0,
        )
        model_id = self.settings.dashscope_asr_model.strip() or "qwen3.8-omni-flash"
        is_omni = "omni" in model_id.lower()
        use_stream = is_omni
        want_video = (
            video_path is not None
            and video_path.exists()
            and bool(self.settings.track_b_video_enabled)
            and is_omni
        )
        track_b_fps = float(self.settings.track_b_video_fps or 0.5)
        chunk_sec = 45.0 if want_video else 90.0
        n_chunks = max(1, int(np.ceil(duration / chunk_sec)))
        all_utts: list[RawUtterance] = []
        all_track_b: list[TrackBEvent] = []
        multimodal_succeeded = False
        idx_counter = 1
        tb_counter = 1

        spk_hint = (
            f"本片段共有 {expected_speakers} 位说话人（标签用 V1..V{expected_speakers} 表示"
            + (f"，参考人物：{', '.join(speaker_names)}" if speaker_names else "")
            + "），请严格区分每次轮换的说话人，千万不要把两个人的对话合并成同一句！"
            if expected_speakers and expected_speakers >= 2
            else "如果片段中有多位说话人，请用 V1、V2 等区分说话人并在换人时切分新句子。"
        )

        def _invoke_omni(msgs: list[dict]) -> str:
            if use_stream:
                stream = client.chat.completions.create(
                    model=model_id,
                    messages=msgs,  # type: ignore[arg-type]
                    stream=True,
                )
                parts: list[str] = []
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        parts.append(chunk.choices[0].delta.content)
                return "".join(parts)
            resp = client.chat.completions.create(
                model=model_id,
                messages=msgs,  # type: ignore[arg-type]
            )
            return resp.choices[0].message.content or ""

        with tempfile.TemporaryDirectory(prefix="affectlens_dsasr_") as tmpd:
            for ci in range(n_chunks):
                if cancel_event is not None and cancel_event.is_set():
                    return [], "zh", [], False
                offset_s = ci * chunk_sec
                seg_dur = min(chunk_sec, duration - offset_s)
                if seg_dur < 0.3:
                    continue
                if progress_cb:
                    mode_txt = f"音画同步 ({track_b_fps:.1f}fps 肢体+声学)" if want_video else "纯音频转写与副语言异常"
                    progress_cb(
                        round(12.0 + 5.5 * (ci / n_chunks), 1),
                        f"B路 · 调用阿里云百炼 {model_id} {mode_txt}（片段 {ci + 1}/{n_chunks}）...",
                    )
                mp3_path = Path(tmpd) / f"chunk_{ci}.mp3"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{offset_s:.2f}",
                        "-t",
                        f"{seg_dur:.2f}",
                        "-i",
                        str(wav_path),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-b:a",
                        "48k",
                        str(mp3_path),
                    ],
                    capture_output=True,
                    check=True,
                )
                b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")

                sampled_frames: list[tuple[float, str]] = []
                if want_video and video_path is not None:
                    sampled_frames = _sample_chunk_video_frames(
                        video_path, offset_s, seg_dur, fps=track_b_fps, max_side=448
                    )

                def _build_messages(include_frames: bool) -> list[dict]:
                    parts: list[dict] = [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:audio/mp3;base64,{b64}",
                                "format": "mp3",
                            },
                        }
                    ]
                    if include_frames and sampled_frames:
                        for _, f_b64 in sampled_frames:
                            parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{f_b64}"},
                                }
                            )
                        frame_ts_list = ", ".join(f"{t:.1f}s" for t, _ in sampled_frames)
                        vis_clause = (
                            f"同时按时间顺序附带了本段视频每隔约 {1.0/max(track_b_fps, 0.2):.1f} 秒抽取的 {len(sampled_frames)} 帧画面"
                            f"（相对本段时刻：{frame_ts_list}）。请结合画面同步标注清晰的肢体与自我安抚微动作"
                            "（摸鼻/摸脖子/摸脸/搓手/整理衣领/身体后仰/抱臂防御/耸肩/坐姿突变/手势骤停）。"
                        )
                    else:
                        vis_clause = "仅基于音频标注副语言与声音异常点。"

                    extra_b = f"\n【B 路提取补充准则】\n{track_b_prompt.strip()}\n" if track_b_prompt.strip() else ""
                    parts.append(
                        {
                            "type": "text",
                            "text": (
                                f"请精准逐句转写这段 {seg_dur:.1f} 秒片段，并同步提取 B 路异常锚点。{spk_hint}\n"
                                f"{vis_clause}{extra_b}\n"
                                "严格仅返回合法 JSON 对象（不要包含 JSON 之外的任何文字）：\n"
                                "{\n"
                                '  "utterances": [{"start": 0.0, "end": 2.4, "speaker": "V1", "text": "原话文本", '
                                '"vocal_emotion": "neutral|happy|angry|sad|tense_fearful", "events": ["笑声/叹气等，无则为空数组"]}],\n'
                                '  "track_b_events": [{"t": 12.4, "start": 11.8, "end": 13.0, '
                                '"category": "paralinguistic|body_language", '
                                '"cue_type": "语速突变|反常停顿|吸气叹气吞咽|声线发紧颤抖|口误重复|音量骤降|摸鼻摸脖子|搓手整理衣领|身体后仰|抱臂防御|耸肩|坐姿突变", '
                                '"speaker": "V1", "severity": 1.0, "description": "15-35字客观描述，只写观察到的声音或肢体动作"}]\n'
                                "}\n"
                                "注意：时间戳均使用相对本片段起点（0.0 到 "
                                f"{seg_dur:.1f}）的秒数；只输出确有发生的高置信异常点（没有则 track_b_events 为空数组），不要编造。"
                            ),
                        }
                    )
                    return [{"role": "user", "content": parts}]

                used_frames_this_chunk = bool(sampled_frames)
                try:
                    content = _invoke_omni(_build_messages(include_frames=used_frames_this_chunk))
                    if used_frames_this_chunk:
                        multimodal_succeeded = True
                except Exception as mm_exc:
                    if not used_frames_this_chunk:
                        raise
                    logger.warning(
                        "Track B multimodal chunk %d failed (%s); falling back to pure-audio for this chunk.",
                        ci + 1,
                        safe_error(mm_exc, self.settings),
                    )
                    content = _invoke_omni(_build_messages(include_frames=False))

                items, tb_items = _parse_dashscope_chunk_json(content)

                for item in items:
                    txt = str(item.get("text", "")).strip()
                    if not txt:
                        continue
                    s_t = round(offset_s + max(0.0, min(seg_dur, float(item.get("start", 0.0)))), 3)
                    e_t = round(offset_s + max(0.0, min(seg_dur, float(item.get("end", seg_dur)))), 3)
                    if e_t <= s_t:
                        e_t = round(s_t + 0.4, 3)
                    v_emo = str(item.get("vocal_emotion", "neutral")).strip() or "neutral"
                    evs = [str(e) for e in (item.get("events") or []) if str(e).strip()]
                    all_utts.append(
                        RawUtterance(
                            index=idx_counter,
                            start_t=s_t,
                            end_t=e_t,
                            text=txt,
                            language="zh",
                            voice_cluster_id=str(item.get("speaker", "V1")).strip() or "V1",
                            chunk_index=ci,
                            acoustic=AcousticCue(vocal_emotion=v_emo, audio_events=evs),
                        )
                    )
                    idx_counter += 1

                for tb in tb_items:
                    desc = str(tb.get("description", "")).strip()
                    cue_type = str(tb.get("cue_type", "")).strip() or "异常线索"
                    if not desc and not cue_type:
                        continue
                    try:
                        rel_t = float(tb.get("t", tb.get("timestamp", tb.get("start", 0.0))))
                        rel_s = float(tb.get("start", max(0.0, rel_t - 0.5)))
                        rel_e = float(tb.get("end", min(seg_dur, rel_t + 0.5)))
                    except (TypeError, ValueError):
                        continue
                    abs_t = round(offset_s + max(0.0, min(seg_dur, rel_t)), 3)
                    abs_s = round(offset_s + max(0.0, min(seg_dur, rel_s)), 3)
                    abs_e = round(offset_s + max(0.0, min(seg_dur, rel_e)), 3)
                    if abs_e <= abs_s:
                        abs_e = round(abs_s + 0.6, 3)
                    cat_raw = str(tb.get("category", "paralinguistic")).strip().lower()
                    cat = "body_language" if "body" in cat_raw or any(
                        kw in cue_type for kw in ("摸", "手", "衣", "仰", "抱臂", "耸肩", "坐姿", "肢体")
                    ) else "paralinguistic"
                    try:
                        sev = float(np.clip(float(tb.get("severity", 1.0)), 0.4, 2.0))
                    except (TypeError, ValueError):
                        sev = 1.0
                    all_track_b.append(
                        TrackBEvent(
                            event_id=f"TB_{tb_counter:03d}",
                            timestamp=abs_t,
                            start_time=abs_s,
                            end_time=abs_e,
                            category=cat,  # type: ignore[arg-type]
                            cue_type=cue_type[:40],
                            description=(desc or cue_type)[:120],
                            severity=round(sev, 2),
                            speaker_hint=str(tb.get("speaker", "")).strip() or None,
                        )
                    )
                    tb_counter += 1
        return all_utts, "zh", all_track_b, multimodal_succeeded

    def _transcribe_cloud_openai(
        self,
        wav_path: Path,
        progress_cb: Optional[Callable[[float, str], None]],
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[RawUtterance], str]:
        if not self.settings.openai_api_key.strip():
            raise ValueError("未配置 OpenAI / 兼容 API Key")
        from openai import OpenAI

        if progress_cb:
            progress_cb(13.0, f"正在调用云端兼容语音接口 ({self.settings.openai_asr_model})...")
        client = OpenAI(
            api_key=self.settings.openai_api_key.strip(),
            base_url=self.settings.openai_base_url.strip() or None,
            timeout=180.0,
        )
        import wave
        import io
        raw_utts = []
        language = "zh"
        with wave.open(str(wav_path), "rb") as source:
            rate = source.getframerate()
            while source.tell() < source.getnframes():
                if cancel_event and cancel_event.is_set():
                    return [], language
                offset = source.tell() / rate
                audio = io.BytesIO()
                audio.name = "chunk.wav"
                with wave.open(audio, "wb") as window:
                    window.setparams(source.getparams())
                    window.writeframes(source.readframes(rate * 600))
                end = source.tell() / rate
                if end <= offset:
                    raise ValueError("音轨损坏，无法读取后续语音")
                audio.seek(0)
                resp = client.audio.transcriptions.create(
                    model=self.settings.openai_asr_model or "whisper-1", file=audio,
                    response_format="verbose_json", timestamp_granularities=["word", "segment"],
                )
                language = getattr(resp, "language", None) or language
                segments = getattr(resp, "segments", None) or []
                if not segments and getattr(resp, "text", ""):
                    raise ValueError("语音接口未返回时间戳，转用本地识别")
                for seg in segments:
                    txt = str(seg.text or "").strip()
                    start_t = max(offset, offset + float(seg.start))
                    end_t = min(end, offset + float(seg.end))
                    if txt and end_t > start_t:
                        raw_utts.append(RawUtterance(index=len(raw_utts)+1, start_t=round(start_t, 3),
                            end_t=round(end_t, 3), text=txt, language=language))
        return raw_utts, language

    def _cluster_utterance_voiceprints(
        self,
        y: np.ndarray,
        sr: int,
        utts: list[RawUtterance],
        expected_speakers: int,
        *,
        is_cloud_chunked: bool = False,
        chunk_sec: float = 45.0,
        track_b_events: Optional[list[TrackBEvent]] = None,
    ) -> bool:
        """
        Extract 192-D FunASR CAM++ voiceprint embeddings for every utterance and build
        exact `expected_speakers` global voice clusters (V1..VN) using Ward linkage on
        L2-normalized embeddings + duration-weighted Spherical K-Means refinement.

        Crucially:
          - Ward linkage avoids average-linkage's failure mode of peeling off 2-3 noisy
            fragments into a separate cluster while merging two real speakers together.
          - When `is_cloud_chunked=True` (e.g. DashScope Qwen-Omni 45s chunks or Gemini
            150s chunks), each chunk's local V1/V2 labels are stateless and frequently swap
            across chunk boundaries! We align EACH chunk's local labels to the global
            CAM++ speaker centroids via 1-to-1 Hungarian `linear_sum_assignment`, preserving
            within-chunk turn boundaries while making V1..VN 100% consistent across the
            entire video!
        Returns True if global CAM++ voiceprint clustering/alignment succeeded.
        """
        if expected_speakers < 2 or len(utts) < 2:
            for u in utts:
                if not u.voice_cluster_id:
                    u.voice_cluster_id = "V1"
            return False

        if self._get_campp() is None:
            return False

        embs: dict[int, np.ndarray] = {}
        for idx, u in enumerate(utts):
            s_i = max(0, int(u.start_t * sr))
            e_i = min(len(y), int(u.end_t * sr))
            seg = y[s_i:e_i]
            if len(seg) < int(0.35 * sr):
                continue
            try:
                res = self._speech_generate("campp", input=seg)
                vec = res[0]["spk_embedding"].detach().cpu().numpy().reshape(-1).astype(np.float64)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-8:
                    embs[idx] = vec / nrm
            except Exception as exc:
                logger.debug("CAM++ embedding skipped for utt %d: %s", u.index, exc)

        if len(embs) < expected_speakers:
            return False

        # Prefer clean speech turns (>= 1.1s, excluding parenthetical sound tags like "（叹气）")
        strong_ids = [
            i
            for i in embs
            if (utts[i].end_t - utts[i].start_t) >= 1.1
            and not utts[i].text.strip().startswith(("（", "(", "["))
        ]
        seed_ids = strong_ids if len(strong_ids) >= 2 * expected_speakers else list(embs.keys())
        ref = np.stack([embs[i] for i in seed_ids], axis=0)

        # Ward linkage on unit vectors minimizes within-cluster cosine variance (balanced, outlier-resistant)
        labels_seed = cut_tree(
            linkage(pdist(ref, metric="euclidean"), method="ward"),
            n_clusters=expected_speakers,
        ).ravel()

        # 3 rounds of duration-weighted Spherical K-Means refinement for tight global voiceprint centroids
        weights = np.array(
            [min(5.0, max(0.35, utts[i].end_t - utts[i].start_t)) for i in seed_ids],
            dtype=np.float64,
        )
        centers = np.zeros((expected_speakers, ref.shape[1]), dtype=np.float64)
        for _ in range(3):
            new_centers = []
            for k in range(expected_speakers):
                mask = labels_seed == k
                if not np.any(mask):
                    new_centers.append(ref[k % len(ref)])
                    continue
                c = (ref[mask] * weights[mask, None]).sum(axis=0)
                new_centers.append(c / max(1e-8, float(np.linalg.norm(c))))
            centers = np.stack(new_centers, axis=0)
            labels_seed = (ref @ centers.T).argmax(axis=1)

        if is_cloud_chunked and any(u.voice_cluster_id for u in utts):
            # Align EVERY independent cloud ASR chunk's local V1/V2 labels to global CAM++ centroids!
            # Infer chunk_index cleanly if not already stamped (e.g. legacy audio_cache.json)
            has_explicit_chunks = len({u.chunk_index for u in utts}) > 1
            chunk_of = [
                u.chunk_index if has_explicit_chunks else int(max(0.0, u.start_t) // max(10.0, chunk_sec))
                for u in utts
            ]
            chunk_maps: dict[int, dict[str, str]] = {}
            for ci in sorted(set(chunk_of)):
                c_idxs = [i for i, c_val in enumerate(chunk_of) if c_val == ci]
                local_labels = sorted({utts[i].voice_cluster_id for i in c_idxs if utts[i].voice_cluster_id})
                if not local_labels:
                    continue
                score_mat = np.zeros((len(local_labels), expected_speakers), dtype=np.float64)
                for i in c_idxs:
                    if i not in embs:
                        continue
                    lbl = utts[i].voice_cluster_id
                    if lbl not in local_labels:
                        continue
                    li = local_labels.index(lbl)
                    dur_w = min(4.0, max(0.3, utts[i].end_t - utts[i].start_t))
                    score_mat[li] += dur_w * (embs[i] @ centers.T)
                r_ind, c_ind = linear_sum_assignment(-score_mat)
                chunk_maps[ci] = {local_labels[int(r)]: f"V{int(c) + 1}" for r, c in zip(r_ind, c_ind)}

            for i, u in enumerate(utts):
                ci = chunk_of[i]
                mapped = chunk_maps.get(ci, {}).get(u.voice_cluster_id or "")
                if mapped:
                    u.voice_cluster_id = mapped
                elif i in embs:
                    best_k = int(np.argmax(embs[i] @ centers.T))
                    u.voice_cluster_id = f"V{best_k + 1}"

            if track_b_events:
                for ev in track_b_events:
                    if not ev.speaker_hint:
                        continue
                    ci = int(max(0.0, ev.timestamp) // max(10.0, chunk_sec))
                    mapped = chunk_maps.get(ci, {}).get(ev.speaker_hint)
                    if mapped:
                        ev.speaker_hint = mapped
            logger.info("CAM++ aligned %d cloud ASR chunks into %d global voice clusters: %s", len(chunk_maps), expected_speakers, chunk_maps)
            return True

        # Local Whisper / unlabeled utterances: assign each valid utterance to nearest global CAM++ centroid
        for idx, emb in embs.items():
            best_k = int(np.argmax(emb @ centers.T))
            utts[idx].voice_cluster_id = f"V{best_k + 1}"
        # Leave sub-0.35s fragments without embeddings to visual lip-motion fallback.
        return True

    def analyze_wav(
        self,
        wav_path: Optional[Path],
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        expected_speakers: Optional[int] = None,
        speaker_names: Optional[list[str]] = None,
        video_path: Optional[Path] = None,
        track_b_prompt: str = "",
    ) -> AudioAnalysisResult:
        if wav_path is None or not wav_path.exists():
            return AudioAnalysisResult(
                has_audio=False,
                language="unknown",
                utterances=[],
                acoustic_stress_timeline=[],
                voice_activity_intervals=[],
            )

        def _prog(pct: float, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        def _cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        _prog(9.0, "正在读取音频波形并提取基频/声学韵律特征...")
        y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
        duration = len(y) / float(sr)
        if duration < 0.25 or float(np.max(np.abs(y))) < 1e-4:
            return AudioAnalysisResult(
                has_audio=False,
                language="unknown",
                utterances=[],
                acoustic_stress_timeline=[],
                voice_activity_intervals=[],
            )

        # 1. Track-level acoustic prosody (0.5s hop)
        hop = 512
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)

        try:
            f0 = _pitch_track(y, sr, hop)
            voiced_mask = (rms > np.percentile(rms, 35)) & (f0 > 70) & (f0 < 430)
            voiced_f0 = f0[voiced_mask]
        except Exception:
            f0 = np.zeros_like(rms)
            voiced_mask = np.zeros_like(rms, dtype=bool)
            voiced_f0 = np.array([], dtype=np.float64)

        base_f0_mean = float(np.median(voiced_f0)) if len(voiced_f0) > 5 else 160.0
        base_f0_std = max(18.0, float(np.std(voiced_f0)) if len(voiced_f0) > 5 else 30.0)
        base_rms_mean = float(np.median(rms[rms > 1e-4])) if np.any(rms > 1e-4) else 0.02
        base_rms_std = max(0.008, float(np.std(rms[rms > 1e-4])) if np.any(rms > 1e-4) else 0.01)

        acoustic_stress_timeline: list[tuple[float, float]] = []
        t_cursor = 0.0
        while t_cursor <= duration:
            lo, hi = np.searchsorted(rms_times, [t_cursor, t_cursor + 0.5])
            if hi > lo:
                seg_rms = float(np.mean(rms[lo:hi]))
                pitches = f0[lo:hi][voiced_mask[lo:hi]]
                seg_f0 = float(np.mean(pitches)) if len(pitches) else base_f0_mean
                seg_f0_std = float(np.std(pitches)) if len(pitches) > 2 else 0.0
                pz = max(0.0, (seg_f0 - base_f0_mean) / base_f0_std)
                ez = max(0.0, (seg_rms - base_rms_mean) / base_rms_std)
                jitter_term = min(1.0, seg_f0_std / 60.0)
                stress_val = float(np.clip(0.22 * pz + 0.18 * ez + 0.25 * jitter_term, 0.0, 1.0))
            else:
                stress_val = 0.0
            acoustic_stress_timeline.append((round(t_cursor, 2), round(stress_val, 3)))
            t_cursor += 0.5

        if _cancelled():
            return AudioAnalysisResult(False, "unknown", [], [], [])

        # 2. Speech Transcription (Cloud ASR or Local Whisper large-v3-turbo with turn-splitting)
        raw_utts: list[RawUtterance] = []
        track_b_events: list[TrackBEvent] = []
        track_b_multimodal_used = False
        detected_lang = "zh"
        asr_backend = "local_whisper"

        if self.asr_provider != "local":
            try:
                if self.asr_provider == "gemini":
                    raw_utts, detected_lang = self._transcribe_cloud_gemini(
                        wav_path,
                        duration,
                        expected_speakers,
                        speaker_names or [],
                        progress_cb,
                        cancel_event,
                    )
                    asr_backend = "cloud_gemini"
                elif self.asr_provider == "dashscope":
                    raw_utts, detected_lang, track_b_events, track_b_multimodal_used = self._transcribe_cloud_dashscope(
                        wav_path,
                        duration,
                        expected_speakers,
                        speaker_names or [],
                        progress_cb,
                        cancel_event,
                        video_path=video_path,
                        track_b_prompt=track_b_prompt,
                    )
                    asr_backend = "cloud_dashscope"
                elif self.asr_provider == "openai_compatible":
                    raw_utts, detected_lang = self._transcribe_cloud_openai(wav_path, progress_cb, cancel_event)
                    asr_backend = "cloud_openai"
            except Exception as exc:
                logger.warning("Cloud ASR (%s) failed (%s); falling back to local Whisper.", self.asr_provider, safe_error(exc, self.settings))
                raw_utts = []

        if _cancelled():
            return AudioAnalysisResult(False, "unknown", [], [], [])
        if not raw_utts:
            asr_backend = "local_whisper"
            _prog(11.0, f"正在加载本地最强 Whisper ({self.whisper_model_size}) 模型...")
            _prog(13.0, f"正在转写多语种语音与词级时间戳 (总长 {duration:.0f}s)...")
            segments_list, detected_lang = self._transcribe_video(y.astype(np.float32, copy=False), cancel_event)

            turn_idx = 1
            for seg_i, seg in enumerate(segments_list, start=1):
                if _cancelled():
                    return AudioAnalysisResult(False, detected_lang, [], [], [])
                text = (seg.text or "").strip()
                if not text:
                    continue
                s_t = round(float(seg.start), 3)
                e_t = round(float(seg.end), 3)
                if e_t <= s_t:
                    e_t = s_t + 0.2
                words_list = []
                if getattr(seg, "words", None):
                    for w in seg.words:
                        words_list.append(
                            {
                                "word": (w.word or "").strip(),
                                "start": round(float(w.start), 3),
                                "end": round(float(w.end), 3),
                            }
                        )
                # Split long multi-turn banter segments on pauses/punctuation!
                split_turns = _split_words_into_dialogue_turns(s_t, e_t, text, words_list)
                for ts, te, t_txt, t_words in split_turns:
                    raw_utts.append(
                        RawUtterance(
                            index=turn_idx,
                            start_t=ts,
                            end_t=te,
                            text=t_txt,
                            language=detected_lang,
                            words=t_words,
                        )
                    )
                    turn_idx += 1
                if seg_i % 3 == 0:
                    frac = min(1.0, e_t / max(1.0, duration))
                    _prog(
                        round(13.0 + 3.5 * frac, 1),
                        f"正在转写语音 ({e_t:.0f}s / {duration:.0f}s · 已切分 {len(raw_utts)} 句)...",
                    )

        vad_intervals = [(u.start_t, u.end_t) for u in raw_utts]

        # 3. Neural Voiceprint Diarization (FunASR CAM++) when >= 2 speakers expected.
        #    ALWAYS runs even for cloud ASR (DashScope 45s chunks / Gemini 150s chunks) so
        #    stateless per-chunk V1/V2 labels NEVER swap speakers across chunk boundaries!
        n_spk = expected_speakers or 1
        voiceprint_aligned = False
        needs_campp = (
            self.enable_voiceprint
            and n_spk >= 2
            and len(raw_utts) >= 2
        )
        if needs_campp and not _cancelled():
            is_chunked_cloud = asr_backend in ("cloud_dashscope", "cloud_gemini")
            c_sec = 150.0 if asr_backend == "cloud_gemini" else (45.0 if track_b_multimodal_used else 120.0)
            _prog(
                17.2,
                f"正在运行 FunASR CAM++ 全局声纹校准（统一对齐 {n_spk} 位主讲人跨分片声纹）...",
            )
            voiceprint_aligned = self._cluster_utterance_voiceprints(
                y,
                sr,
                raw_utts,
                n_spk,
                is_cloud_chunked=is_chunked_cloud,
                chunk_sec=c_sec,
                track_b_events=track_b_events,
            )

        # 4. Per-utterance acoustic prosody & FunASR SenseVoice SER
        rates: list[float] = []
        for u in raw_utts:
            dur = max(0.25, u.end_t - u.start_t)
            rates.append(_effective_char_count(u.text) / dur)
        base_rate_mean = float(np.median(rates)) if rates else 4.0
        base_rate_std = max(1.0, float(np.std(rates)) if len(rates) > 2 else 1.5)

        if self.enable_funasr_ser and asr_backend != "cloud_gemini":
            _prog(18.5, f"正在运行 FunASR SenseVoice 语音情绪与笑声/叹气事件分析（共 {len(raw_utts)} 句）...")
            ser_model = self._get_funasr_ser() is not None
        else:
            ser_model = None
        ser_backend = (
            "cloud_gemini_audio"
            if asr_backend == "cloud_gemini"
            else ("funasr_sensevoice" if ser_model else "prosody")
        )

        prev_end = 0.0
        for u, rate in zip(raw_utts, rates):
            pre_pause = round(min(5.0, max(0.0, u.start_t - prev_end)), 3)
            prev_end = u.end_t

            hes_dur = 0.0
            if len(u.words) >= 2:
                for w1, w2 in zip(u.words[:-1], u.words[1:]):
                    gap = float(w2["start"]) - float(w1["end"])
                    if gap > 0.30:
                        hes_dur += gap
            dur = max(0.25, u.end_t - u.start_t)
            hes_ratio = round(float(np.clip(hes_dur / dur, 0.0, 1.0)), 3)

            lo = np.searchsorted(rms_times, u.start_t)
            hi = np.searchsorted(rms_times, u.end_t, side="right")
            pitches = f0[lo:hi][voiced_mask[lo:hi]]
            if len(pitches):
                p_mean = float(np.mean(pitches))
                p_std = float(np.std(pitches))
            else:
                p_mean = base_f0_mean
                p_std = 0.0
            e_rms = float(np.mean(rms[lo:hi])) if hi > lo else base_rms_mean

            p_z = round((p_mean - base_f0_mean) / base_f0_std, 2)
            e_z = round((e_rms - base_rms_mean) / base_rms_std, 2)
            r_z = round((rate - base_rate_mean) / base_rate_std, 2)

            vocal_emo, vocal_scores = _prosody_vocal_emotion(p_z, e_z, r_z, p_std)
            # Keep cloud-provided vocal emotion / events if present
            if u.acoustic.vocal_emotion and u.acoustic.vocal_emotion != "neutral":
                vocal_emo = u.acoustic.vocal_emotion
            audio_events = list(u.acoustic.audio_events)

            if ser_model:
                try:
                    s_idx = max(0, int(u.start_t * sr))
                    e_idx = min(len(y), int(u.end_t * sr))
                    if e_idx - s_idx > int(0.35 * sr):
                        res = self._speech_generate("funasr", input=y[s_idx:e_idx], cache={}, language="auto", use_itn=False)
                        raw_txt = str(res[0].get("text", "")) if res else ""
                        for tag, mapped in (
                            ("<|HAPPY|>", "happy"),
                            ("<|ANGRY|>", "angry"),
                            ("<|SAD|>", "sad"),
                            ("<|FEARFUL|>", "tense_fearful"),
                            ("<|DISGUSTED|>", "disgust"),
                            ("<|SURPRISED|>", "surprised"),
                            ("<|NEUTRAL|>", "neutral"),
                        ):
                            if tag in raw_txt:
                                vocal_emo = mapped
                        for ev_tag, label in (
                            ("<|Laughter|>", "笑声"),
                            ("<|Cry|>", "哭泣/哽咽"),
                            ("<|Cough|>", "咳嗽"),
                            ("<|Sneeze|>", "喷嚏"),
                            ("<|Applause|>", "掌声"),
                        ):
                            if ev_tag in raw_txt and label not in audio_events:
                                audio_events.append(label)
                except Exception as exc:
                    logger.debug("FunASR segment SER skipped: %s", exc)

            u.acoustic = AcousticCue(
                pitch_mean_hz=round(p_mean, 1),
                pitch_std_hz=round(p_std, 1),
                pitch_zscore=p_z,
                energy_rms=round(e_rms, 4),
                energy_zscore=e_z,
                speech_rate_cps=round(rate, 2),
                speech_rate_zscore=r_z,
                pre_pause_sec=pre_pause,
                internal_hesitation_ratio=hes_ratio,
                filler_words=_find_fillers(u.text),
                vocal_emotion=vocal_emo,
                vocal_emotion_scores=vocal_scores,
                audio_events=audio_events,
            )

        # 5. Supplement Track B with deterministic librosa/SenseVoice paralinguistic anomalies
        #    (ensures strong acoustic anchors even in local Whisper / pure-audio modes!)
        tb_idx = len(track_b_events) + 1
        for u in raw_utts:
            ac = u.acoustic
            cues: list[tuple[str, float, str]] = []
            if abs(ac.pitch_zscore) >= 2.0:
                cues.append((
                    "声线发紧/音高骤变",
                    min(1.8, abs(ac.pitch_zscore) / 1.8),
                    f"音高偏离个人基线 {ac.pitch_zscore:+.1f}σ（{ac.pitch_mean_hz:.0f}Hz）",
                ))
            if abs(ac.speech_rate_zscore) >= 1.9:
                cues.append((
                    "语速突变",
                    min(1.6, abs(ac.speech_rate_zscore) / 1.8),
                    f"语速骤变为 {ac.speech_rate_cps:.1f}字/秒（{ac.speech_rate_zscore:+.1f}σ）",
                ))
            if ac.pre_pause_sec >= 1.6:
                cues.append((
                    "反常起句停顿",
                    min(1.6, ac.pre_pause_sec / 2.0),
                    f"开口前异常停顿 {ac.pre_pause_sec:.1f}s 后才回答「{u.text[:16]}」",
                ))
            if ac.internal_hesitation_ratio >= 0.24 or len(ac.filler_words) >= 3:
                cues.append((
                    "句中卡顿/填充词密集",
                    1.25,
                    f"句中停顿占比 {int(ac.internal_hesitation_ratio*100)}% / 犹豫词 {'、'.join(ac.filler_words[:3])}",
                ))
            if ac.energy_zscore <= -1.7:
                cues.append((
                    "音量骤降",
                    1.3,
                    f"说到「{u.text[:16]}」时音量骤降（{ac.energy_zscore:+.1f}σ）",
                ))
            for ev_lbl in ac.audio_events:
                if any(k in ev_lbl for k in ("叹", "吸气", "咽", "哭", "哽咽", "咳", "笑")):
                    cues.append((f"副语言事件({ev_lbl})", 1.2, f"伴随明显「{ev_lbl}」"))
            if cues:
                cues.sort(key=lambda x: x[1], reverse=True)
                top_type, top_sev, top_desc = cues[0]
                t_anchor = round(u.start_t + min(0.8, 0.35 * (u.end_t - u.start_t)), 3)
                if not any(
                    abs(existing.timestamp - t_anchor) < 1.2 and existing.category == "paralinguistic"
                    for existing in track_b_events
                ):
                    track_b_events.append(
                        TrackBEvent(
                            event_id=f"TB_{tb_idx:03d}",
                            timestamp=t_anchor,
                            start_time=round(u.start_t, 3),
                            end_time=round(min(u.end_t, u.start_t + 2.5), 3),
                            category="paralinguistic",
                            cue_type=top_type,
                            description=top_desc[:120],
                            severity=round(float(top_sev), 2),
                            speaker_hint=u.voice_cluster_id,
                        )
                    )
                    tb_idx += 1
        track_b_events.sort(key=lambda e: e.timestamp)

        return AudioAnalysisResult(
            has_audio=True,
            language=detected_lang,
            utterances=raw_utts,
            acoustic_stress_timeline=acoustic_stress_timeline,
            voice_activity_intervals=vad_intervals,
            ser_backend=ser_backend,
            asr_backend=asr_backend,
            inference_devices=self.inference_devices,
            track_b_events=track_b_events,
            track_b_multimodal_used=track_b_multimodal_used,
            voiceprint_aligned=voiceprint_aligned,
        )

    def _pcm_to_wav_bytes(self, pcm_float32: np.ndarray, sr: int = 16000) -> bytes:
        import io
        import wave

        clipped = np.clip(pcm_float32, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    def transcribe_pcm_chunk(
        self,
        pcm_float32: np.ndarray,
        sr: int = 16000,
        asr_mode: str = "local",
    ) -> tuple[str, AcousticCue]:
        """Quick transcription + prosody for Live Webcam audio chunks (~2-3s).
        Supports local thread-safe Whisper OR low-latency cloud APIs (does not contend
        with Video Studio CPU when using cloud ASR!).
        """
        if pcm_float32.size < int(0.35 * sr):
            return "", AcousticCue()
        rms_val = float(np.sqrt(np.mean(pcm_float32 * pcm_float32)))
        if rms_val < 0.008:
            return "", AcousticCue()

        text = ""
        mode = (asr_mode or "local").strip()

        if mode != "local":
            try:
                wav_bytes = self._pcm_to_wav_bytes(pcm_float32, sr)
                if mode == "dashscope" and self.settings.dashscope_api_key.strip():
                    from openai import OpenAI

                    client = OpenAI(
                        api_key=self.settings.dashscope_api_key.strip(),
                        base_url=self.settings.dashscope_base_url.strip(),
                        timeout=10.0, max_retries=0,
                    )
                    model_id = self.settings.dashscope_asr_model.strip() or "qwen3.8-omni-flash"
                    b64 = base64.b64encode(wav_bytes).decode("ascii")
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": f"data:audio/wav;base64,{b64}",
                                        "format": "wav",
                                    },
                                },
                                {"type": "text", "text": "仅输出这段语音的逐字转写文本，不要任何解释；若无人声返回空字符串。"},
                            ],
                        }
                    ]
                    if "omni" in model_id.lower():
                        stream = client.chat.completions.create(
                            model=model_id, messages=msgs, stream=True  # type: ignore[arg-type]
                        )
                        text = "".join(
                            c.choices[0].delta.content
                            for c in stream
                            if c.choices and c.choices[0].delta and c.choices[0].delta.content
                        ).strip()
                    else:
                        resp = client.chat.completions.create(model=model_id, messages=msgs)  # type: ignore[arg-type]
                        text = (resp.choices[0].message.content or "").strip()
                elif mode == "gemini" and self.settings.gemini_api_key.strip():
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=self.settings.gemini_api_key.strip(),
                                          http_options=types.HttpOptions(timeout=10000))
                    resp = client.models.generate_content(
                        model=self.settings.gemini_model.strip() or "gemini-3.6-flash",
                        contents=[
                            "仅输出这段短语音的逐字转写文本，不要任何解释；无人声请返回空。",
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                        ],
                    )
                    text = (resp.text or "").strip()
                elif mode == "openai_compatible" and self.settings.openai_api_key.strip():
                    import io
                    from openai import OpenAI

                    client = OpenAI(
                        api_key=self.settings.openai_api_key.strip(),
                        base_url=self.settings.openai_base_url.strip() or None,
                        timeout=10.0, max_retries=0,
                    )
                    bio = io.BytesIO(wav_bytes)
                    bio.name = "chunk.wav"
                    resp = client.audio.transcriptions.create(
                        model=self.settings.openai_asr_model or "whisper-1",
                        file=bio,
                    )
                    text = (getattr(resp, "text", "") or "").strip()
            except Exception as exc:
                logger.warning("Live cloud ASR (%s) failed (%s); falling back to local Whisper.", mode, safe_error(exc, self.settings))
                text = ""

        if not text and mode == "local":
            # Non-blocking acquire guard prevents live chunks piling up if video pipeline holds Whisper
            acquired = self._whisper_lock.acquire(timeout=2.5)
            if not acquired:
                return "", AcousticCue()
            try:
                segments, _ = self._get_whisper().transcribe(
                    pcm_float32,
                    beam_size=1,
                    vad_filter=True,
                    word_timestamps=False,
                )
                text = " ".join((s.text or "").strip() for s in segments).strip()
            finally:
                self._whisper_lock.release()
        elif not text:
            # Cloud ASR failed; try quick non-blocking local Whisper fallback
            if self._whisper_lock.acquire(timeout=1.0):
                try:
                    whisper = self._get_whisper()
                    segments, _ = whisper.transcribe(
                        pcm_float32,
                        beam_size=1,
                        vad_filter=True,
                        word_timestamps=False,
                    )
                    text = " ".join((s.text or "").strip() for s in segments).strip()
                finally:
                    self._whisper_lock.release()
        if not text:
            return "", AcousticCue()

        try:
            f0 = librosa.yin(pcm_float32, fmin=65, fmax=450, sr=sr)
            vf0 = f0[(f0 > 70) & (f0 < 430)]
            p_mean = float(np.median(vf0)) if len(vf0) > 3 else 160.0
            p_std = float(np.std(vf0)) if len(vf0) > 3 else 0.0
        except Exception:
            p_mean, p_std = 160.0, 0.0

        dur = len(pcm_float32) / float(sr)
        rate = _effective_char_count(text) / max(0.3, dur)
        vocal_emo, vocal_scores = _prosody_vocal_emotion(
            (p_mean - 165.0) / 40.0,
            (rms_val - 0.03) / 0.02,
            (rate - 4.0) / 1.5,
            p_std,
        )
        cue = AcousticCue(
            pitch_mean_hz=round(p_mean, 1),
            pitch_std_hz=round(p_std, 1),
            energy_rms=round(rms_val, 4),
            speech_rate_cps=round(rate, 2),
            filler_words=_find_fillers(text),
            vocal_emotion=vocal_emo,
            vocal_emotion_scores=vocal_scores,
        )
        return text, cue
