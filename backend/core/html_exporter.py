"""
Self-Contained Interactive HTML Replay Exporter ("录屏级离线分享包")
===================================================================
Packages an analyzed AffectLens session into a single standalone `.html` file
that anyone can double-click and open offline in any modern browser (Chrome,
Safari, Edge, Firefox) with ZERO backend and ZERO external CDN dependencies.

Features inside the exported single `.html` file:
  - Hardware-compressed universal H.264/AAC MP4 video decoded into a Blob URL
    for silky 60fps scrubbing, 0.25x-1.5x speed, and ±0.2s frame stepping
  - Live Canvas HUD overlay: active-speaker reticle, emotion + stress/cognitive
    load badges, facial landmarks + gaze vector, and optional 478-point face mesh
  - Synced lyrics-style Left Panel: Utterance breakdown + Real-time Mind-Stream
    ("言行+读心 | 仅言行 | 仅读心"), auto-highlighting & auto-scrolling with playback
  - Live Right Panel: Dynamic frame-by-frame FACS AU bar dashboard + Duchenne
    smile stats + Micro-Expression & 2x3 Forensic Grid cards with HD lightbox
  - Interactive Multi-Track SVG Timeline (Stress / Cognitive Load / Valence +
    micro-expression pins + live playhead, click/drag anywhere to seek)
  - Full 4-Layer Deep Psychological & Mind-Reading Report with clickable
    timestamp jump pills and speaker filter bar
"""
from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Literal, Optional

import cv2

from backend.config import SESSIONS_DIR
from backend.core.pipeline import load_result
from backend.schemas import SessionAnalysisResult

logger = logging.getLogger("affectlens.html_export")

ShareVideoQuality = Literal["compact", "balanced", "high", "none"]

_QUALITY_SPECS: dict[str, dict[str, str | int]] = {
    "compact": {
        "max_side": 640,
        "fps": 24,
        "v_bitrate": "420k",
        "crf": "30",
        "a_bitrate": "48k",
        "label": "轻享版 480p",
    },
    "balanced": {
        "max_side": 960,
        "fps": 25,
        "v_bitrate": "780k",
        "crf": "26",
        "a_bitrate": "64k",
        "label": "高清分享版 720p",
    },
    "high": {
        "max_side": 1280,
        "fps": 30,
        "v_bitrate": "1400k",
        "crf": "23",
        "a_bitrate": "96k",
        "label": "超清演示版 1080p",
    },
}


def _safe_json_for_script(obj: object) -> str:
    """Serialize JSON safely for embedding inside HTML <script> tags (prevents </script> injection)."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _prepare_share_video(
    video_path: Path,
    sdir: Path,
    quality: ShareVideoQuality,
) -> Optional[Path]:
    """Compress source video to universal H.264/AAC MP4 cached under session dir."""
    if quality == "none" or not video_path.is_file():
        return None

    spec = _QUALITY_SPECS.get(quality, _QUALITY_SPECS["balanced"])
    out_path = sdir / f"share_video_{quality}.mp4"
    if (
        out_path.is_file()
        and out_path.stat().st_size > 20_000
        and out_path.stat().st_mtime >= video_path.stat().st_mtime
    ):
        return out_path

    # If original video is already compact H.264 MP4 below target budget, reuse directly for "high"
    orig_mb = video_path.stat().st_size / (1024 * 1024)
    if quality == "high" and video_path.suffix.lower() == ".mp4" and orig_mb <= 28.0:
        return video_path

    max_side = int(spec["max_side"])
    fps = int(spec["fps"])
    v_bitrate = str(spec["v_bitrate"])
    crf = str(spec["crf"])
    a_bitrate = str(spec["a_bitrate"])

    vf = (
        f"scale='if(gt(iw,ih),min({max_side},iw),-2)'"
        f":'if(gt(iw,ih),-2,min({max_side},ih))'"
    )
    tmp_path = out_path.with_suffix(".tmp.mp4")

    # Try Apple Silicon hardware VideoToolbox first, fallback to software libx264
    encoder_variants = (
        ["-c:v", "h264_videotoolbox", "-b:v", v_bitrate],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", crf, "-maxrate", v_bitrate, "-bufsize", v_bitrate],
    )
    for v_args in encoder_variants:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-r",
            str(fps),
            *v_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "1",
            "-ar",
            "22050",
            "-b:a",
            a_bitrate,
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=360,
            )
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 20_000:
                tmp_path.replace(out_path)
                logger.info(
                    "Prepared share video (%s): %.1f MB -> %.1f MB",
                    quality,
                    orig_mb,
                    out_path.stat().st_size / (1024 * 1024),
                )
                return out_path
        except Exception as exc:
            logger.warning("ffmpeg share encode failed (%s): %s", v_args[1], exc)
        tmp_path.unlink(missing_ok=True)

    # Last-resort fallback: if original is modest mp4, use it directly
    if video_path.suffix.lower() == ".mp4" and orig_mb <= 65.0:
        return video_path
    return None


def _encode_crop_data_uri(crop_path: Path, max_dim: int, jpeg_q: int) -> Optional[str]:
    if not crop_path.is_file():
        return None
    try:
        img = cv2.imread(str(crop_path))
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
            img = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _collect_embedded_crops(result: SessionAnalysisResult, crops_dir: Path) -> dict[str, str]:
    """Encode ONLY referenced avatars, 3-frame strips, and 2x3 forensic grids as crisp compact JPEGs."""
    out: dict[str, str] = {}
    if not crops_dir.is_dir():
        return out

    def _add(fname: Optional[str], max_dim: int, q: int) -> None:
        if not fname or fname in out:
            return
        if not re.fullmatch(r"[\w.-]+\.(jpg|jpeg|png)", fname):
            return
        uri = _encode_crop_data_uri(crops_dir / fname, max_dim=max_dim, jpeg_q=q)
        if uri:
            out[fname] = uri

    for p in result.persons:
        _add(p.avatar_crop, max_dim=128, q=78)
    for m in result.micro_expressions:
        _add(m.onset_crop, max_dim=168, q=74)
        _add(m.apex_crop, max_dim=168, q=76)
        _add(m.offset_crop, max_dim=168, q=74)
        _add(m.grid_crop, max_dim=780, q=78)
        _add(m.context_crop, max_dim=760, q=74)
    for ff in result.forensic_findings:
        _add(ff.grid_crop, max_dim=780, q=78)
        _add(ff.context_crop, max_dim=760, q=74)
    return out


def _safe_download_filename(title: str, session_id: str, quality: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|\s]+', "_", (title or "").strip()).strip("_")[:42]
    suffix = "无视频" if quality == "none" else ("轻享" if quality == "compact" else ("超清" if quality == "high" else "回放"))
    return f"AffectLens_{clean or session_id[:8]}_{suffix}.html"


def build_share_html_file(
    session_id: str,
    quality: ShareVideoQuality = "balanced",
    include_mesh: bool = True,
) -> tuple[Path, str]:
    """
    Build (or reuse up-to-date cached) standalone offline HTML replay package.
    Returns (html_file_path, suggested_download_filename).
    """
    sdir = SESSIONS_DIR / session_id
    analysis_path = sdir / "analysis.json"
    if not analysis_path.is_file():
        raise FileNotFoundError("分析结果不存在")

    result = load_result(session_id)
    if result is None:
        raise FileNotFoundError("无法读取分析结果")

    mesh_path = sdir / "face_mesh.json.gz"
    use_mesh = bool(include_mesh and mesh_path.is_file() and mesh_path.stat().st_size <= 5 * 1024 * 1024)

    video_path = (sdir / result.filename) if result.filename else None
    share_video = _prepare_share_video(video_path, sdir, quality) if (video_path and video_path.is_file()) else None

    crops_map = _collect_embedded_crops(result, sdir / "crops")
    session_dict = result.model_dump(mode="json")

    mesh_b64 = ""
    if use_mesh:
        try:
            mesh_b64 = base64.b64encode(mesh_path.read_bytes()).decode("ascii")
        except OSError:
            mesh_b64 = ""

    meta_info = {
        "has_video": share_video is not None,
        "quality": quality,
        "quality_label": _QUALITY_SPECS.get(quality, {}).get("label", "无视频报告") if share_video else "纯报告版（无视频）",
        "has_mesh478": bool(mesh_b64),
    }

    safe_title = (
        result.title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )

    out_html = sdir / f"share_replay_{quality}_{'m' if mesh_b64 else 'n'}.html"
    tmp_html = out_html.with_suffix(".tmp.html")

    head_html = _HTML_HEAD_TEMPLATE.replace("__PAGE_TITLE__", f"AffectLens 回放 · {safe_title}")

    with tmp_html.open("w", encoding="utf-8") as f:
        f.write(head_html)
        f.write('\n<script id="affectlens-meta" type="application/json">')
        f.write(_safe_json_for_script(meta_info))
        f.write("</script>\n")

        f.write('<script id="affectlens-data" type="application/json">')
        f.write(_safe_json_for_script(session_dict))
        f.write("</script>\n")

        f.write('<script id="affectlens-crops" type="application/json">')
        f.write(_safe_json_for_script(crops_map))
        f.write("</script>\n")

        if mesh_b64:
            f.write('<script id="affectlens-mesh-gz-b64" type="text/plain">')
            f.write(mesh_b64)
            f.write("</script>\n")

        # Stream base64 video directly in 3 MB aligned chunks (3 * 1024 * 1024 is divisible by 3 -> clean base64 concat!)
        if share_video is not None and share_video.is_file():
            f.write('<script id="affectlens-video-b64" type="text/plain">')
            chunk_sz = 3 * 1024 * 1024
            with share_video.open("rb") as vf:
                while True:
                    chunk = vf.read(chunk_sz)
                    if not chunk:
                        break
                    f.write(base64.b64encode(chunk).decode("ascii"))
            f.write("</script>\n")

        f.write(_HTML_APP_SCRIPT)
        f.write("\n</body>\n</html>\n")

    tmp_html.replace(out_html)
    logger.info(
        "Built standalone share HTML for %s (%s): %.2f MB",
        session_id,
        quality,
        out_html.stat().st_size / (1024 * 1024),
    )
    return out_html, _safe_download_filename(result.title, session_id, quality)


# ---------------------------------------------------------------------------
# Standalone Offline HTML Replay Player (Opus Military-Avionics Aesthetic)
# Zero external fonts/scripts/CDN — 100% offline in Chrome/Safari/Edge/Firefox
# ---------------------------------------------------------------------------

_HTML_HEAD_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>__PAGE_TITLE__</title>
<style>
:root{
  --ground:#0d1012;
  --panel:#13181b;
  --raised:#1b2226;
  --well:#0a0d0f;
  --line:#262e33;
  --line-2:#343f46;
  --ink:#e9edee;
  --ink-2:#b6c0c5;
  --dim:#85939b;
  --mute:#5d6b73;
  --act:#e9edee;
  --act-ink:#111518;
  --ok:#36c77c;
  --warn:#f5a623;
  --crit:#ef5b5b;
  --info:#56b4e9;
  --alt:#c084fc;
  --bill:#f3c623;
  --mono:"SF Mono","Menlo","JetBrains Mono","Consolas",ui-monospace,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei","Helvetica Neue",sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:var(--ground);color:var(--ink);font-family:var(--sans);font-size:13px;line-height:1.5;-webkit-font-smoothing:antialiased}
button{font:inherit;color:inherit;background:none;border:none;cursor:pointer}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:var(--well)}
::-webkit-scrollbar-thumb{background:var(--line-2);border-radius:2px}
::-webkit-scrollbar-thumb:hover{background:var(--mute)}

/* Top Header Bar */
.topbar{position:sticky;top:0;z-index:30;background:var(--ground);border-bottom:1px solid var(--line-2)}
.topbar-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding:10px 16px}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.brand-mark{font-weight:700;letter-spacing:-0.02em;font-size:14px;color:var(--ink);white-space:nowrap}
.brand-sep{width:1px;height:14px;background:var(--line-2)}
.session-title{font-weight:700;font-size:14px;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:44vw}
.session-meta{font-size:11px;color:var(--dim);margin-top:2px}
.badge{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:2px;font-size:11px;border:1px solid var(--line-2);background:var(--panel);color:var(--ink-2);white-space:nowrap}
.badge-ok{border-color:rgba(54,199,124,.4);background:rgba(54,199,124,.12);color:var(--ok)}
.badge-warn{border-color:rgba(245,166,35,.4);background:rgba(245,166,35,.12);color:var(--warn)}
.badge-crit{border-color:rgba(239,91,91,.45);background:rgba(239,91,91,.14);color:var(--crit)}
.badge-alt{border-color:rgba(192,132,252,.4);background:rgba(192,132,252,.12);color:var(--alt)}
.badge-info{border-color:rgba(86,180,233,.4);background:rgba(86,180,233,.12);color:var(--info)}

/* Speaker Bar */
.speaker-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:6px 16px;border-top:1px solid var(--line);background:var(--panel)}
.spk-btn{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border:1px solid var(--line-2);border-radius:3px;font-size:12px;color:var(--ink-2);background:var(--ground);transition:.12s}
.spk-btn:hover{border-color:var(--dim);color:var(--ink)}
.spk-btn[aria-pressed="true"]{background:var(--act);color:var(--act-ink);border-color:var(--act);font-weight:700}
.spk-avatar{width:20px;height:20px;border-radius:2px;object-fit:cover;border:1px solid var(--line-2)}
.hotkey-hint{margin-left:auto;font-size:11px;color:var(--mute)}

/* Main 3-Column Studio Cockpit */
.cockpit{display:grid;gap:1px;background:var(--line);grid-template-columns:minmax(360px,1.08fr) minmax(360px,1.05fr) minmax(320px,0.92fr);align-items:stretch}
.cockpit.landscape{grid-template-columns:minmax(350px,1fr) minmax(440px,1.5fr) minmax(310px,0.9fr)}
@media (max-width:1180px){
  .cockpit,.cockpit.landscape{grid-template-columns:1fr}
  .col-panel{height:520px!important;position:static!important}
}
.col-panel{display:flex;flex-direction:column;background:var(--panel);overflow:hidden;height:calc(100vh - 108px);min-height:540px}
.panel-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 12px;min-height:44px;border-bottom:1px solid var(--line);background:var(--panel);flex-shrink:0}
.panel-title{font-size:12px;font-weight:700;color:var(--ink)}
.panel-sub{font-size:11px;color:var(--dim)}

/* Segmented Controls & Buttons */
.seg{display:inline-flex;border:1px solid var(--line-2);border-radius:3px;overflow:hidden;background:var(--well)}
.seg button{padding:3px 8px;font-size:11px;color:var(--dim);border-right:1px solid var(--line);transition:.12s;white-space:nowrap}
.seg button:last-child{border-right:none}
.seg button:hover{color:var(--ink)}
.seg button[aria-pressed="true"]{background:var(--act);color:var(--act-ink);font-weight:700}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:5px;padding:4px 10px;border:1px solid var(--line-2);border-radius:3px;font-size:11px;color:var(--ink);background:var(--raised);transition:.12s;white-space:nowrap}
.btn:hover{border-color:var(--dim)}
.btn-primary{background:var(--act);color:var(--act-ink);border-color:var(--act);font-weight:700}
.btn-primary:hover{opacity:.92}
.toggle{padding:3px 8px;border:1px solid var(--line-2);border-radius:3px;font-size:11px;color:var(--dim);background:var(--well)}
.toggle[aria-pressed="true"]{border-color:var(--act);color:var(--ink);background:var(--raised);font-weight:700}

/* Center Video Stage */
.video-col{display:flex;flex-direction:column;background:var(--panel);min-width:0}
.stage-wrap{position:relative;flex:1;min-height:300px;background:#050708;display:flex;align-items:center;justify-content:center;overflow:hidden}
.stage-box{position:relative;max-width:100%;max-height:100%;display:flex;align-items:center;justify-content:center}
.stage-box video{display:block;max-width:100%;max-height:calc(100vh - 220px);width:auto;height:auto;cursor:pointer;background:#000}
.stage-box canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.no-video-box{padding:48px 24px;text-align:center;color:var(--dim);font-size:12px}

/* Scrubber & Controls */
.scrubber-bar{padding:8px 12px 4px;border-top:1px solid var(--line);background:var(--panel)}
.scrub-track{position:relative;height:18px;display:flex;align-items:center;cursor:pointer;user-select:none}
.scrub-rail{position:relative;width:100%;height:5px;background:var(--line);border-radius:1px;overflow:visible}
.scrub-fill{position:absolute;left:0;top:0;bottom:0;background:var(--act);width:0%}
.scrub-pin{position:absolute;top:-3px;width:2px;height:11px;background:var(--crit);opacity:.85;pointer-events:none}
.scrub-thumb{position:absolute;top:50%;width:10px;height:14px;background:#fff;border:1px solid #000;transform:translate(-50%,-50%);border-radius:1px;pointer-events:none}
.transport{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:6px 12px 10px;background:var(--panel)}
.transport-left,.transport-right{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.time-readout{font-size:12px;color:var(--ink-2)}

/* Left Split: Utterances + Mind Stream */
.left-split{flex:1;min-height:0;display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line)}
.left-split.single{grid-template-columns:1fr}
.scroll-pane{overflow-y:auto;background:var(--ground);min-height:0}
.scroll-pane.mind-bg{background:#0b0e11}
.sub-col-head{position:sticky;top:0;z-index:5;display:flex;align-items:center;justify-content:space-between;padding:6px 10px;background:var(--panel);border-bottom:1px solid var(--line);font-size:11px;color:var(--dim)}
.card{position:relative;padding:10px 12px;border-bottom:1px solid var(--line);cursor:pointer;transition:background .12s}
.card:hover{background:rgba(27,34,38,.55)}
.card.active{background:var(--raised)}
.card.active::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:#fff}
.card.past .utt-text,.card.past .mind-text{color:var(--dim)}
.card-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;font-size:11px;color:var(--dim)}
.card.active .card-head{color:var(--ink)}
.utt-text{margin-top:5px;font-size:13px;line-height:1.6;color:var(--ink-2)}
.card.active .utt-text{color:#fff;font-weight:700}
.mind-text{margin-top:6px;font-size:13px;line-height:1.68;color:var(--ink-2)}
.card.active .mind-text{color:#fff;font-weight:700}
.mind-cue{margin-top:5px;font-size:11px;line-height:1.5;color:var(--dim)}
.mind-cue b{color:var(--info);font-weight:600;margin-right:4px}
.mini-bars{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:7px}
.mini-bar-lbl{display:flex;justify-content:space-between;font-size:10px;color:var(--dim);margin-bottom:2px}
.mini-track{height:3px;background:var(--line)}
.mini-fill{height:100%}
.tags-row{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.tag-pill{font-size:10px;padding:1px 5px;border:1px solid var(--line-2);border-radius:2px;color:var(--dim);background:var(--panel)}
.utt-thought{margin-top:6px;padding:5px 8px;border-left:2px solid var(--alt);background:rgba(192,132,252,.07);font-size:11.5px;color:var(--ink-2);line-height:1.55}

/* Right Panel: Live AU Dashboard + Micro-Expression Cards */
.au-box{padding:10px 12px;border-bottom:1px solid var(--line);background:var(--panel);flex-shrink:0}
.au-head{display:flex;align-items:center;justify-content:space-between;font-size:11px;color:var(--dim);margin-bottom:7px}
.au-grid{display:grid;gap:4px}
.au-row{display:grid;grid-template-columns:56px 1fr 34px;align-items:center;gap:6px;font-size:11px}
.au-name{color:var(--ink-2)}
.au-track{height:5px;background:var(--well);border:1px solid var(--line)}
.au-fill{height:100%;background:var(--info);transition:width .08s linear}
.au-fill.hot{background:var(--warn)}
.au-fill.crit{background:var(--crit)}
.au-val{text-align:right;color:var(--dim);font-size:10px}
.smile-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px}
.stat-mini{padding:5px 6px;border:1px solid var(--line);background:var(--well);text-align:center}
.stat-mini .v{font-size:14px;font-weight:700;color:var(--ink)}
.stat-mini .k{font-size:10px;color:var(--dim)}

.me-card{padding:10px 12px;border-bottom:1px solid var(--line);cursor:pointer;position:relative}
.me-card:hover{background:rgba(27,34,38,.55)}
.me-card.active{background:var(--raised)}
.me-card.active::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--crit)}
.me-strips{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin-top:7px}
.me-strip-item{position:relative;border:1px solid var(--line);background:#000;overflow:hidden}
.me-strip-item img{display:block;width:100%;aspect-ratio:1/1;object-fit:cover}
.me-strip-cap{position:absolute;left:0;right:0;bottom:0;background:rgba(10,13,15,.82);font-size:10px;padding:1px 4px;color:var(--ink-2);display:flex;justify-content:space-between}
.grid-preview-btn{margin-top:7px;width:100%;text-align:left;border:1px solid var(--line-2);background:var(--well);padding:4px;border-radius:2px}
.grid-preview-btn:hover{border-color:var(--info)}
.grid-preview-btn img{display:block;width:100%;height:auto;max-height:130px;object-fit:contain;background:#000}
.grid-preview-cap{font-size:10px;color:var(--info);margin-top:3px;display:flex;justify-content:space-between}
.me-desc{margin-top:6px;font-size:11.5px;color:var(--dim);line-height:1.5}
.me-vlm{margin-top:5px;padding:5px 7px;border-left:2px solid var(--info);background:rgba(86,180,233,.08);font-size:11px;color:var(--ink-2);line-height:1.5}

/* Bottom Timeline & 4-Layer Report */
.section-block{border-top:1px solid var(--line);background:var(--panel)}
.timeline-wrap{padding:12px 16px}
.timeline-legend{display:flex;flex-wrap:wrap;align-items:center;gap:14px;font-size:11px;color:var(--dim);margin-bottom:8px}
.dot{display:inline-block;width:8px;height:8px;border-radius:1px;margin-right:4px;vertical-align:middle}
.tl-svg-box{position:relative;width:100%;height:146px;background:var(--well);border:1px solid var(--line);cursor:pointer;user-select:none}
.tl-svg-box svg{display:block;width:100%;height:100%}

.report-grid{display:grid;gap:1px;background:var(--line);grid-template-columns:300px 1fr}
@media (max-width:960px){.report-grid{grid-template-columns:1fr}}
.report-pane{background:var(--panel);padding:18px 20px}
.kpi-row{margin-bottom:16px}
.kpi-top{display:flex;justify-content:space-between;align-items:baseline;font-size:12px;color:var(--dim)}
.kpi-val{font-size:20px;font-weight:700;color:var(--ink)}
.kpi-bar{height:4px;background:var(--line);margin-top:6px}
.kpi-bar>div{height:100%}
.layer-title{font-size:13px;font-weight:700;color:var(--ink);margin-bottom:8px;display:flex;align-items:center;gap:8px}
.prose{font-size:13px;line-height:1.75;color:var(--ink-2);max-width:80ch}
.mind-summary-box{margin-top:12px;padding:10px 14px;border-left:2px solid var(--alt);background:var(--ground)}
.cards-2col{display:grid;gap:1px;background:var(--line);grid-template-columns:repeat(auto-fit,minmax(320px,1fr));border-top:1px solid var(--line)}
.insight-card{background:var(--panel);padding:14px 18px}
.insight-item{padding:10px 0;border-bottom:1px solid var(--line)}
.insight-item:last-child{border-bottom:none}
.ts-chip{display:inline-flex;align-items:center;padding:1px 6px;margin:2px 4px 0 0;border:1px solid var(--line-2);border-radius:2px;font-size:11px;color:var(--info);background:var(--well)}
.ts-chip:hover{border-color:var(--info);background:var(--raised)}
.moment-btn{display:grid;grid-template-columns:76px 1fr;gap:10px;width:100%;text-align:left;padding:8px 6px;border-bottom:1px solid var(--line)}
.moment-btn:hover{background:var(--raised)}

/* Lightbox Modal */
.modal-backdrop{position:fixed;inset:0;z-index:90;background:rgba(4,6,8,.82);display:none;align-items:center;justify-content:center;padding:20px}
.modal-backdrop.open{display:flex}
.modal-box{max-width:980px;width:100%;max-height:92vh;display:flex;flex-direction:column;background:var(--panel);border:1px solid var(--line-2);border-radius:3px;overflow:hidden}
.modal-body{overflow-y:auto;padding:16px;display:grid;gap:14px}
.modal-imgs{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.modal-imgs img{width:100%;height:auto;border:1px solid var(--line);background:#000}
</style>
</head>
<body>
<div class="topbar">
  <div class="topbar-row">
    <div class="brand">
      <span class="brand-mark">AffectLens</span>
      <span class="brand-sep"></span>
      <div style="min-width:0">
        <div id="hdr-title" class="session-title">加载中…</div>
        <div id="hdr-meta" class="session-meta num"></div>
      </div>
    </div>
    <div id="hdr-badges" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center"></div>
  </div>
  <div id="speaker-bar" class="speaker-bar"></div>
</div>

<div id="cockpit" class="cockpit">
  <!-- LEFT: Utterances + Real-time Mind Stream -->
  <section class="col-panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">言行拆解 · 实时读心流</div>
        <div id="left-sub" class="panel-sub num"></div>
      </div>
      <div style="display:flex;align-items:center;gap:6px">
        <div class="seg" id="left-view-seg">
          <button type="button" data-view="both" aria-pressed="true">言行+读心</button>
          <button type="button" data-view="utt" aria-pressed="false">仅言行</button>
          <button type="button" data-view="mind" aria-pressed="false">仅读心</button>
        </div>
        <button type="button" id="btn-autofollow" class="toggle" aria-pressed="true" title="播放时像歌词一样自动滚动高亮">跟随</button>
      </div>
    </div>
    <div id="left-split" class="left-split">
      <div id="utt-pane" class="scroll-pane">
        <div class="sub-col-head"><span>逐句言行拆解</span><span id="utt-count" class="num"></span></div>
        <div id="utt-list"></div>
      </div>
      <div id="mind-pane" class="scroll-pane mind-bg">
        <div class="sub-col-head"><span>实时读心流（按时间同步）</span><span id="mind-count" class="num"></span></div>
        <div id="mind-list"></div>
      </div>
    </div>
  </section>

  <!-- CENTER: Video + Real-Time HUD Canvas -->
  <section class="video-col">
    <div class="stage-wrap" id="stage-wrap">
      <div class="stage-box" id="stage-box">
        <video id="video" playsinline preload="auto"></video>
        <canvas id="hud-canvas"></canvas>
      </div>
      <div id="no-video-box" class="no-video-box" style="display:none">
        此分享包为纯报告模式（未内嵌视频），点击下方时间轴或任意发言卡片即可按时间复盘所有实时读数。
      </div>
    </div>
    <div class="scrubber-bar">
      <div class="scrub-track" id="scrub-track" title="点击或拖动跳转进度">
        <div class="scrub-rail" id="scrub-rail">
          <div class="scrub-fill" id="scrub-fill"></div>
          <div id="scrub-pins"></div>
          <div class="scrub-thumb" id="scrub-thumb" style="left:0%"></div>
        </div>
      </div>
    </div>
    <div class="transport">
      <div class="transport-left">
        <button type="button" id="btn-play" class="btn btn-primary">▶ 播放</button>
        <div class="seg num">
          <button type="button" id="btn-step-back" title="后退 0.2s">-0.2s</button>
          <button type="button" id="btn-step-fwd" title="前进 0.2s">+0.2s</button>
        </div>
        <span id="time-readout" class="time-readout num">00:00.0 / 00:00.0</span>
      </div>
      <div class="transport-right">
        <div class="seg num" id="rate-seg">
          <button type="button" data-rate="0.5" aria-pressed="false">0.5×</button>
          <button type="button" data-rate="1" aria-pressed="true">1×</button>
          <button type="button" data-rate="1.5" aria-pressed="false">1.5×</button>
        </div>
        <button type="button" id="btn-hud" class="toggle" aria-pressed="true">HUD</button>
        <div class="seg" id="lm-seg">
          <button type="button" data-lm="off" aria-pressed="false">关</button>
          <button type="button" data-lm="compact" aria-pressed="true">18点</button>
          <button type="button" data-lm="mesh478" aria-pressed="false" id="btn-mesh478" style="display:none">478网格</button>
        </div>
        <button type="button" id="btn-fs" class="btn" title="全屏播放 (F)">全屏</button>
      </div>
    </div>
  </section>

  <!-- RIGHT: Live FACS AU Meter + Micro-Expression Evidence -->
  <section class="col-panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">微表情取证 &amp; 实时 FACS AU</div>
        <div id="right-sub" class="panel-sub num"></div>
      </div>
      <span id="live-gaze-badge" class="badge num">视线 --°</span>
    </div>
    <div class="au-box">
      <div class="au-head">
        <span>实时肌肉动作单元（随视频联动）</span>
        <span id="au-time-lbl" class="num">@00:00.0</span>
      </div>
      <div id="au-bars" class="au-grid"></div>
      <div class="smile-stats num" id="smile-stats"></div>
    </div>
    <div id="me-pane" class="scroll-pane">
      <div id="me-list"></div>
    </div>
  </section>
</div>

<!-- MULTI-TRACK TIMELINE -->
<section class="section-block">
  <div class="panel-head">
    <div>
      <div class="panel-title">多轨联动时间轴（点击或拖动任意位置跳转）</div>
      <div id="tl-person-sub" class="panel-sub"></div>
    </div>
    <div class="timeline-legend">
      <span><i class="dot" style="background:var(--crit)"></i>压力/紧张度</span>
      <span><i class="dot" style="background:var(--warn)"></i>认知负荷</span>
      <span><i class="dot" style="background:var(--ok)"></i>情绪效价 (50=中性)</span>
      <span><i class="dot" style="background:var(--alt)"></i>微表情/异常事件</span>
    </div>
  </div>
  <div class="timeline-wrap">
    <div class="tl-svg-box" id="tl-svg-box"></div>
  </div>
</section>

<!-- 4-LAYER PSYCHOLOGICAL & MIND-READER REPORT -->
<section class="section-block" id="report-root"></section>

<!-- LIGHTBOX MODAL FOR 2x3 FORENSIC GRIDS -->
<div class="modal-backdrop" id="lightbox">
  <div class="modal-box">
    <div class="panel-head">
      <div>
        <div class="panel-title" id="lb-title">法医微表情取证细节</div>
        <div class="panel-sub num" id="lb-sub"></div>
      </div>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn btn-primary" id="lb-seek">跳到该时刻播放</button>
        <button type="button" class="btn" id="lb-close">关闭</button>
      </div>
    </div>
    <div class="modal-body" id="lb-body"></div>
  </div>
</div>
"""

_HTML_APP_SCRIPT = r"""
<script>
(function(){
"use strict";

function parseJsonScript(id, fallback){
  var el = document.getElementById(id);
  if(!el || !el.textContent) return fallback;
  try{ return JSON.parse(el.textContent); }catch(e){ return fallback; }
}

var META = parseJsonScript("affectlens-meta", {});
var SESSION = parseJsonScript("affectlens-data", {});
var CROPS = parseJsonScript("affectlens-crops", {});

var EMO_META = {
  happiness:{label:"愉悦",color:"#36c77c"},
  neutral:{label:"中性",color:"#9ba7ad"},
  surprise:{label:"惊讶",color:"#56b4e9"},
  sadness:{label:"低落",color:"#6b9bd2"},
  anger:{label:"愤怒",color:"#ef5b5b"},
  disgust:{label:"厌恶",color:"#d9822b"},
  fear:{label:"紧张",color:"#f5a623"},
  contempt:{label:"轻蔑",color:"#c084fc"}
};

var AU_ZH = {
  AU1:"内眉上挑", AU2:"外眉上挑", AU4:"皱眉下压", AU5:"睁大双眼",
  AU6:"眼轮匝肌", AU7:"眼睑收紧", AU9:"鼻翼皱起", AU10:"上唇上提",
  AU12:"嘴角上扬", AU14:"酒窝冷笑", AU15:"嘴角下拉", AU17:"下巴抬起",
  AU20:"嘴唇拉伸", AU23_24:"紧抿双唇"
};

var CONF_ZH = {high:"高把握", medium:"中等", low:"推测"};

function esc(s){
  return String(s == null ? "" : s)
    .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
    .replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}

function fmtTime(t){
  var v = Math.max(0, Number(t) || 0);
  var m = Math.floor(v / 60);
  var s = v - m * 60;
  return String(m).padStart(2,"0") + ":" + (s < 10 ? "0" : "") + s.toFixed(1);
}

function nearest(arr, t){
  if(!arr || !arr.length) return null;
  var lo = 0, hi = arr.length - 1;
  while(lo < hi){
    var mid = (lo + hi) >> 1;
    if(arr[mid].t < t) lo = mid + 1; else hi = mid;
  }
  var best = arr[lo];
  if(lo > 0 && Math.abs(arr[lo - 1].t - t) < Math.abs(best.t - t)) best = arr[lo - 1];
  return best;
}

function duchenneText(lbl){
  if(lbl === "genuine_duchenne") return "杜兴真笑";
  if(lbl === "polite_masked") return "礼貌/掩饰笑";
  if(lbl === "ambiguous") return "混合笑";
  return "";
}

function congruenceBadge(score){
  var s = Number(score) || 0;
  if(s >= 72) return {text:"高度一致", cls:"badge-ok", color:"var(--ok)"};
  if(s >= 50) return {text:"存在波动", cls:"badge-warn", color:"var(--warn)"};
  return {text:"显著反差", cls:"badge-crit", color:"var(--crit)"};
}

// State
var state = {
  selectedPerson: (SESSION.persons && SESSION.persons.length > 1) ? "auto" : ((SESSION.persons && SESSION.persons[0]) ? SESSION.persons[0].person_id : "auto"),
  leftView: "both",
  autoFollow: true,
  showHud: true,
  landmarkMode: "compact",
  currentTime: 0,
  playing: false,
  duration: Number(SESSION.duration_sec) || 1,
  activeUttId: null,
  activeMindId: null,
  activeMeId: null,
  meshData: null,
  meshLoading: false,
  lastManualUtt: 0,
  lastManualMind: 0,
  lastManualMe: 0
};

var personNameMap = {};
(SESSION.persons || []).forEach(function(p){ personNameMap[p.person_id] = p.display_name || p.person_id; });

// Decode embedded video Base64 -> Blob URL for silky instant scrubbing
var videoEl = document.getElementById("video");
var canvasEl = document.getElementById("hud-canvas");
var hasVideo = false;
(function initVideo(){
  var vNode = document.getElementById("affectlens-video-b64");
  if(!vNode || !vNode.textContent || !vNode.textContent.trim()){
    videoEl.style.display = "none";
    canvasEl.style.display = "none";
    document.getElementById("no-video-box").style.display = "block";
    return;
  }
  try{
    var b64 = vNode.textContent.trim();
    var chunkChars = 4 * 1024 * 1024;
    var parts = [];
    for(var offset = 0; offset < b64.length; offset += chunkChars){
      var bin = atob(b64.slice(offset, offset + chunkChars));
      var arr = new Uint8Array(bin.length);
      for(var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      parts.push(arr);
    }
    var blob = new Blob(parts, {type:"video/mp4"});
    var url = URL.createObjectURL(blob);
    videoEl.src = url;
    hasVideo = true;
    // Free huge base64 text node from DOM after creating Blob URL
    vNode.textContent = "";
  }catch(err){
    document.getElementById("no-video-box").style.display = "block";
    document.getElementById("no-video-box").textContent = "视频解码失败：" + err;
  }
})();

// Optional lazy decompression of embedded 478-point gzip face mesh
var meshNode = document.getElementById("affectlens-mesh-gz-b64");
if(meshNode && meshNode.textContent && typeof DecompressionStream !== "undefined"){
  document.getElementById("btn-mesh478").style.display = "";
}
function ensureMesh478(){
  if(state.meshData || state.meshLoading || !meshNode || !meshNode.textContent) return;
  if(typeof DecompressionStream === "undefined") return;
  state.meshLoading = true;
  try{
    var bin = atob(meshNode.textContent.trim());
    var bytes = new Uint8Array(bin.length);
    for(var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var ds = new DecompressionStream("gzip");
    var stream = new Blob([bytes]).stream().pipeThrough(ds);
    new Response(stream).json().then(function(obj){
      state.meshData = obj;
      state.meshLoading = false;
      drawHud();
    }).catch(function(){ state.meshLoading = false; });
  }catch(e){ state.meshLoading = false; }
}

// MediaPipe 478 contours for offline mesh HUD
var MP_CONTOURS = [
  [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10],
  [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33],
  [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466,263],
  [46,53,52,65,55,107,66,105,63,70],
  [276,283,282,295,285,336,296,334,293,300],
  [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,61],
  [78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191,78],
  [168,6,197,195,5,4,1,19,94,2],
  [98,97,2,326,327]
];
var MP_RIBS = [
  [234,116,117,118,119,120,121,128,195],
  [454,345,346,347,348,349,350,357,195],
  [98,203,206,216,212,202,57,61],
  [327,423,426,436,432,422,287,291]
];

// Layout orientation
if((SESSION.width || 16) > (SESSION.height || 9) * 1.05){
  document.getElementById("cockpit").classList.add("landscape");
}

// Header & Speaker Bar
function renderHeader(){
  document.getElementById("hdr-title").textContent = SESSION.title || "AffectLens 分析回放";
  var stats = SESSION.processing_stats || {};
  document.getElementById("hdr-meta").textContent =
    (SESSION.width || "-") + "×" + (SESSION.height || "-") +
    " · 时长 " + fmtTime(state.duration) +
    " · 分析 " + (SESSION.analysis_fps || "-") + " fps · " +
    (META.quality_label || "离线回放") +
    (stats.prompt_profile_name ? " · 方案「" + stats.prompt_profile_name + "」" : "");

  var rep = SESSION.report || {};
  var cb = congruenceBadge(rep.overall_congruence_score);
  var badges = [];
  badges.push('<span class="badge ' + cb.cls + ' num">言行一致 ' + Math.round(rep.overall_congruence_score || 0) + ' · ' + cb.text + '</span>');
  badges.push('<span class="badge num">发言 ' + (SESSION.utterances || []).length + ' 句</span>');
  badges.push('<span class="badge badge-alt num">读心节点 ' + (SESSION.inner_monologue_stream || []).length + '</span>');
  badges.push('<span class="badge num">微表情 ' + (SESSION.micro_expressions || []).length + '</span>');
  document.getElementById("hdr-badges").innerHTML = badges.join("");
}

function renderSpeakerBar(){
  var persons = SESSION.persons || [];
  var html = [];
  if(persons.length > 1){
    html.push('<button type="button" class="spk-btn" data-pid="auto" aria-pressed="' + (state.selectedPerson === "auto") + '">自动跟随主讲人</button>');
  }
  persons.forEach(function(p){
    var av = p.avatar_crop && CROPS[p.avatar_crop] ? '<img class="spk-avatar" src="' + CROPS[p.avatar_crop] + '" alt="" />' : '';
    html.push(
      '<button type="button" class="spk-btn" data-pid="' + esc(p.person_id) + '" aria-pressed="' + (state.selectedPerson === p.person_id) + '">' +
      av + '<span>' + esc(p.display_name || p.person_id) + '</span>' +
      '<span class="num" style="opacity:.7;font-size:10px">' + (p.utterance_count || 0) + '句</span></button>'
    );
  });
  html.push('<span class="hotkey-hint">离线交互回放 · 空格播放/暂停 · ←/→ 步进 · 点击任意语句/时间戳跳转</span>');
  var bar = document.getElementById("speaker-bar");
  bar.innerHTML = html.join("");
  bar.querySelectorAll(".spk-btn").forEach(function(btn){
    btn.addEventListener("click", function(){
      state.selectedPerson = btn.getAttribute("data-pid") || "auto";
      renderSpeakerBar();
      renderLeftLists();
      renderMicroList();
      renderTimeline();
      syncAllToTime(state.currentTime, true);
    });
  });
}

// Left Pane: Utterances + Real-time Mind Stream
function getFilteredUtterances(){
  var all = SESSION.utterances || [];
  if(state.selectedPerson === "auto") return all;
  return all.filter(function(u){ return u.speaker_id === state.selectedPerson; });
}
function getFilteredMind(){
  var all = SESSION.inner_monologue_stream || [];
  if(state.selectedPerson === "auto") return all;
  return all.filter(function(e){ return e.person_id === state.selectedPerson; });
}

function renderLeftLists(){
  var utts = getFilteredUtterances();
  var minds = getFilteredMind();
  document.getElementById("left-sub").textContent = utts.length + " 句发言 · " + minds.length + " 条思绪";
  document.getElementById("utt-count").textContent = utts.length + " 句";
  document.getElementById("mind-count").textContent = minds.length + " 条";

  var uHtml = utts.map(function(u){
    var cb = congruenceBadge(u.congruence_score);
    var pName = personNameMap[u.speaker_id] || u.speaker_id;
    var emo = EMO_META[u.dominant_face_emotion] || EMO_META.neutral;
    var db = duchenneText(u.duchenne_label);
    var tags = (u.evidence_tags || []).slice(0, 4).map(function(t){ return '<span class="tag-pill">' + esc(t) + '</span>'; }).join("");
    return (
      '<div class="card" data-utt-id="' + esc(u.id) + '" data-start="' + u.start_t + '" data-end="' + u.end_t + '">' +
        '<div class="card-head">' +
          '<span class="num">' + fmtTime(u.start_t) + '–' + fmtTime(u.end_t) + '　' + esc(pName) + '</span>' +
          '<span class="badge ' + cb.cls + ' num">一致 ' + Math.round(u.congruence_score || 0) + '</span>' +
        '</div>' +
        '<div class="utt-text">「' + esc(u.text) + '」</div>' +
        '<div class="tags-row">' +
          '<span class="tag-pill" style="color:' + emo.color + '">表情 ' + emo.label + '</span>' +
          (db ? '<span class="tag-pill">' + esc(db) + '</span>' : '') +
          tags +
        '</div>' +
        '<div class="mini-bars">' +
          '<div><div class="mini-bar-lbl"><span>压力</span><span class="num">' + Math.round(u.stress_score || 0) + '</span></div><div class="mini-track"><div class="mini-fill" style="width:' + Math.min(100, u.stress_score || 0) + '%;background:var(--crit)"></div></div></div>' +
          '<div><div class="mini-bar-lbl"><span>认知负荷</span><span class="num">' + Math.round(u.cognitive_load_score || 0) + '</span></div><div class="mini-track"><div class="mini-fill" style="width:' + Math.min(100, u.cognitive_load_score || 0) + '%;background:var(--warn)"></div></div></div>' +
        '</div>' +
        (u.inferred_thought ? '<div class="utt-thought">' + esc(u.inferred_thought) + '</div>' : '') +
      '</div>'
    );
  }).join("");
  document.getElementById("utt-list").innerHTML = uHtml || '<div style="padding:24px;color:var(--mute);text-align:center">暂无发言记录</div>';

  var mHtml = minds.map(function(m){
    var pName = personNameMap[m.person_id] || m.person_id;
    var conf = CONF_ZH[m.confidence] || m.confidence || "";
    return (
      '<div class="card" data-mind-id="' + esc(m.id) + '" data-start="' + m.start_t + '" data-end="' + m.end_t + '">' +
        '<div class="card-head">' +
          '<span class="num">' + fmtTime(m.start_t) + '–' + fmtTime(m.end_t) + '　' + esc(pName) + '</span>' +
          '<div style="display:flex;gap:5px;align-items:center">' +
            (m.psychological_shift ? '<span class="badge badge-alt">' + esc(m.psychological_shift) + '</span>' : '') +
            '<span style="font-size:10px;color:var(--mute)">' + esc(conf) + '</span>' +
          '</div>' +
        '</div>' +
        '<div class="mind-text">' + esc(m.inner_thought) + '</div>' +
        (m.trigger_cue ? '<div class="mind-cue"><b>线索</b>' + esc(m.trigger_cue) + '</div>' : '') +
      '</div>'
    );
  }).join("");
  document.getElementById("mind-list").innerHTML = mHtml || '<div style="padding:24px;color:var(--mute);text-align:center">暂无实时读心流</div>';

  document.querySelectorAll("#utt-list .card").forEach(function(el){
    el.addEventListener("click", function(){
      state.lastManualUtt = 0;
      seekTo(Number(el.getAttribute("data-start")) || 0, true);
    });
  });
  document.querySelectorAll("#mind-list .card").forEach(function(el){
    el.addEventListener("click", function(){
      state.lastManualMind = 0;
      seekTo(Math.max(0, (Number(el.getAttribute("data-start")) || 0) - 0.15), true);
    });
  });
}

// Right Pane: Micro-Expression & Forensic 2x3 Grid Cards
function getFilteredMicros(){
  var all = SESSION.micro_expressions || [];
  if(state.selectedPerson === "auto") return all;
  return all.filter(function(m){ return m.person_id === state.selectedPerson; });
}

var forensicByGrid = {};
(SESSION.forensic_findings || []).forEach(function(ff){
  if(ff.grid_crop) forensicByGrid[ff.grid_crop] = ff;
});

function renderMicroList(){
  var list = getFilteredMicros();
  document.getElementById("right-sub").textContent = list.length + " 个微表情/异常事件";
  var html = list.map(function(m){
    var pName = personNameMap[m.person_id] || m.person_id;
    var hasGrid = m.grid_crop && CROPS[m.grid_crop];
    var stripImgs = [
      {k:"起始", t:m.onset_t, c:m.onset_crop},
      {k:"峰值", t:m.apex_t, c:m.apex_crop},
      {k:"回落", t:m.offset_t, c:m.offset_crop}
    ].filter(function(x){ return x.c && CROPS[x.c]; });

    var stripHtml = stripImgs.length ? (
      '<div class="me-strips">' + stripImgs.map(function(x){
        return '<div class="me-strip-item"><img src="' + CROPS[x.c] + '" alt="" loading="lazy" /><div class="me-strip-cap"><span>' + x.k + '</span><span class="num">' + x.t.toFixed(1) + 's</span></div></div>';
      }).join("") + '</div>'
    ) : '';

    var gridBtn = hasGrid ? (
      '<button type="button" class="grid-preview-btn" data-open-grid="' + esc(m.id) + '">' +
        '<img src="' + CROPS[m.grid_crop] + '" alt="2x3取证网格" loading="lazy" />' +
        '<div class="grid-preview-cap"><span>点击放大高清 2×3 时序取证网格</span><span>' + (m.sources || []).join("+") + '</span></div>' +
      '</button>'
    ) : '';

    return (
      '<div class="me-card" data-me-id="' + esc(m.id) + '" data-apex="' + m.apex_t + '">' +
        '<div class="card-head">' +
          '<span style="font-weight:700;color:var(--ink)">' + esc(m.label_zh || m.category) + '</span>' +
          '<span class="num">' + esc(pName) + ' · ' + fmtTime(m.apex_t) + ' · ' + (m.duration_ms || 0) + 'ms</span>' +
        '</div>' +
        '<div class="tags-row num">' +
          (m.primary_aus || []).map(function(a){ return '<span class="tag-pill">' + esc(a) + '</span>'; }).join("") +
          '<span class="tag-pill">Z=' + Number(m.peak_z_score || 0).toFixed(2) + '</span>' +
        '</div>' +
        gridBtn +
        stripHtml +
        (m.description ? '<div class="me-desc">' + esc(m.description) + '</div>' : '') +
        (m.cloud_vlm_note ? '<div class="me-vlm">' + esc(m.cloud_vlm_note) + '</div>' : '') +
      '</div>'
    );
  }).join("");
  document.getElementById("me-list").innerHTML = html || '<div style="padding:24px;color:var(--mute);text-align:center">暂无微表情记录</div>';

  document.querySelectorAll("#me-list .me-card").forEach(function(el){
    el.addEventListener("click", function(ev){
      if(ev.target.closest("[data-open-grid]")) return;
      state.lastManualMe = 0;
      seekTo(Math.max(0, (Number(el.getAttribute("data-apex")) || 0) - 0.35), true);
    });
  });
  document.querySelectorAll("[data-open-grid]").forEach(function(btn){
    btn.addEventListener("click", function(ev){
      ev.stopPropagation();
      openLightbox(btn.getAttribute("data-open-grid"));
    });
  });
}

// Lightbox Modal for 2x3 Grids
var lbSeekTime = 0;
function openLightbox(meId){
  var m = (SESSION.micro_expressions || []).find(function(x){ return x.id === meId; });
  if(!m) return;
  lbSeekTime = Math.max(0, (m.apex_t || 0) - 0.5);
  var ff = (m.grid_crop && forensicByGrid[m.grid_crop]) || null;
  document.getElementById("lb-title").textContent = (m.label_zh || m.category) + " · " + (personNameMap[m.person_id] || m.person_id);
  document.getElementById("lb-sub").textContent = fmtTime(m.onset_t) + "–" + fmtTime(m.offset_t) + " · 持续 " + m.duration_ms + "ms · Z=" + Number(m.peak_z_score || 0).toFixed(2);
  var imgs = [];
  if(m.grid_crop && CROPS[m.grid_crop]) imgs.push('<div><div style="font-size:11px;color:var(--dim);margin-bottom:4px">高清人脸时序网格（#1 → #6）</div><img src="' + CROPS[m.grid_crop] + '" alt="" /></div>');
  if(m.context_crop && CROPS[m.context_crop]) imgs.push('<div><div style="font-size:11px;color:var(--dim);margin-bottom:4px">全景肢体语境帧</div><img src="' + CROPS[m.context_crop] + '" alt="" /></div>');
  var notes = [];
  if(ff){
    if(ff.expression_transition) notes.push('<p><b>表情演变：</b>' + esc(ff.expression_transition) + '</p>');
    if(ff.frame_sequence_notes) notes.push('<p><b>逐帧取证：</b>' + esc(ff.frame_sequence_notes) + '</p>');
    if(ff.smile_authenticity) notes.push('<p><b>真假笑判别：</b>' + esc(ff.smile_authenticity) + '</p>');
    if(ff.body_context_note) notes.push('<p><b>肢体语境：</b>' + esc(ff.body_context_note) + '</p>');
    if(ff.transcript_window) notes.push('<p><b>前后逐字稿：</b>' + esc(ff.transcript_window) + '</p>');
  } else if(m.cloud_vlm_note){
    notes.push('<p>' + esc(m.cloud_vlm_note) + '</p>');
  }
  document.getElementById("lb-body").innerHTML =
    '<div class="modal-imgs">' + imgs.join("") + '</div>' +
    (notes.length ? '<div class="prose" style="font-size:12.5px;display:grid;gap:6px">' + notes.join("") + '</div>' : '');
  document.getElementById("lightbox").classList.add("open");
}
document.getElementById("lb-close").addEventListener("click", function(){ document.getElementById("lightbox").classList.remove("open"); });
document.getElementById("lightbox").addEventListener("click", function(ev){ if(ev.target === this) this.classList.remove("open"); });
document.getElementById("lb-seek").addEventListener("click", function(){
  document.getElementById("lightbox").classList.remove("open");
  seekTo(lbSeekTime, true);
});

// Live FACS AU Meter Panel
function resolveActivePerson(t){
  var persons = SESSION.persons || [];
  if(!persons.length) return null;
  if(state.selectedPerson !== "auto"){
    return persons.find(function(p){ return p.person_id === state.selectedPerson; }) || persons[0];
  }
  var ov = nearest(SESSION.frame_overlays || [], t);
  if(ov && ov.faces){
    var spk = ov.faces.find(function(f){ return f.is_active_speaker; });
    if(spk){
      var found = persons.find(function(p){ return p.person_id === spk.person_id; });
      if(found) return found;
    }
  }
  return persons[0];
}

function updateLiveAuPanel(t){
  var p = resolveActivePerson(t);
  if(!p) return;
  document.getElementById("au-time-lbl").textContent = (p.display_name || p.person_id) + " @" + fmtTime(t);
  var pt = nearest(p.timeline || [], t);
  var aus = (pt && pt.aus) || {};
  var keys = Object.keys(aus).filter(function(k){ return k !== "AU45"; });
  keys.sort(function(a, b){ return (aus[b] || 0) - (aus[a] || 0); });
  var topKeys = keys.slice(0, 6);
  if(!topKeys.length) topKeys = ["AU1","AU4","AU6","AU12","AU14","AU23_24"];

  document.getElementById("au-bars").innerHTML = topKeys.map(function(k){
    var pct = Math.round(Math.max(0, Math.min(1, Number(aus[k]) || 0)) * 100);
    var cls = pct >= 65 ? "crit" : (pct >= 38 ? "hot" : "");
    return '<div class="au-row num"><span class="au-name" title="' + esc(AU_ZH[k] || k) + '">' + esc(k) + '</span><div class="au-track"><div class="au-fill ' + cls + '" style="width:' + pct + '%"></div></div><span class="au-val">' + pct + '%</span></div>';
  }).join("");

  var gazeDeg = pt ? Math.round(pt.gaze_aversion_deg || 0) : 0;
  var gazeBadge = document.getElementById("live-gaze-badge");
  gazeBadge.textContent = "视线偏离 " + gazeDeg + "°";
  gazeBadge.className = "badge num " + (gazeDeg >= 22 ? "badge-warn" : "");

  var sm = p.smile_stats || {genuine:0, polite_masked:0};
  var bpm = pt && pt.blink_rate_bpm ? Math.round(pt.blink_rate_bpm) : Math.round(p.baseline_blink_bpm || 15);
  document.getElementById("smile-stats").innerHTML =
    '<div class="stat-mini"><div class="v" style="color:var(--ok)">' + (sm.genuine || 0) + '</div><div class="k">杜兴真笑</div></div>' +
    '<div class="stat-mini"><div class="v" style="color:var(--warn)">' + (sm.polite_masked || 0) + '</div><div class="k">礼貌假笑</div></div>' +
    '<div class="stat-mini"><div class="v">' + bpm + '</div><div class="k">眨眼/分</div></div>';
}

// Canvas HUD Drawing
function strokeReticle(ctx, x, y, w, h){
  var c = Math.max(8, Math.min(20, Math.min(w, h) * 0.18));
  ctx.beginPath();
  ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
  ctx.moveTo(x + w - c, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + c);
  ctx.moveTo(x + w, y + h - c); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - c, y + h);
  ctx.moveTo(x + c, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - c);
  ctx.stroke();
}

function drawHud(){
  if(!hasVideo) return;
  var rect = canvasEl.getBoundingClientRect();
  var cw = Math.max(1, Math.round(rect.width));
  var ch = Math.max(1, Math.round(rect.height));
  var dpr = window.devicePixelRatio || 1;
  if(canvasEl.width !== Math.round(cw * dpr) || canvasEl.height !== Math.round(ch * dpr)){
    canvasEl.width = Math.round(cw * dpr);
    canvasEl.height = Math.round(ch * dpr);
  }
  var ctx = canvasEl.getContext("2d");
  if(!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if(!state.showHud) return;

  var sample = nearest(SESSION.frame_overlays || [], state.currentTime);
  if(!sample || Math.abs(sample.t - state.currentTime) > 0.45) return;

  var ox = 0, oy = 0, rw = cw, rh = ch;
  if(videoEl.videoWidth > 0 && videoEl.videoHeight > 0){
    var va = videoEl.videoWidth / videoEl.videoHeight;
    var ba = cw / ch;
    if(va > ba){ rw = cw; rh = cw / va; oy = (ch - rh) / 2; }
    else { rh = ch; rw = ch * va; ox = (cw - rw) / 2; }
  }

  var meshSample = (state.landmarkMode === "mesh478" && state.meshData && state.meshData.samples)
    ? nearest(state.meshData.samples, state.currentTime) : null;
  if(meshSample && Math.abs(meshSample.t - state.currentTime) > 0.45) meshSample = null;

  (sample.faces || []).forEach(function(face){
    var isFocused = state.selectedPerson === "auto"
      ? (face.is_active_speaker || sample.faces.length <= 2)
      : (face.person_id === state.selectedPerson);
    var x1 = ox + face.bbox.x1 * rw, y1 = oy + face.bbox.y1 * rh;
    var x2 = ox + face.bbox.x2 * rw, y2 = oy + face.bbox.y2 * rh;
    var bw = x2 - x1, bh = y2 - y1;
    var emo = EMO_META[face.dominant_emotion] || EMO_META.neutral;
    var strokeColor = face.is_active_speaker ? "#ffffff" : (isFocused ? emo.color : "rgba(155,167,173,0.55)");

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = face.is_active_speaker ? 2.6 : (isFocused ? 1.8 : 1.1);
    strokeReticle(ctx, x1, y1, bw, bh);

    if(state.landmarkMode === "mesh478" && meshSample){
      var mf = (meshSample.faces || []).find(function(f){ return f.person_id === face.person_id; })
        || (sample.faces.length === 1 && meshSample.faces.length === 1 ? meshSample.faces[0] : null);
      if(mf && mf.pts && mf.pts.length >= 936){
        var inv = 1 / (state.meshData.scale || 10000);
        var trace = function(loop){
          ctx.beginPath();
          for(var i = 0; i < loop.length; i++){
            var idx = loop[i];
            var px = ox + mf.pts[idx*2]*inv*rw, py = oy + mf.pts[idx*2+1]*inv*rh;
            if(i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.stroke();
        };
        ctx.strokeStyle = isFocused ? "rgba(86,180,233,0.34)" : "rgba(155,167,173,0.18)";
        ctx.lineWidth = 0.8;
        MP_RIBS.forEach(trace);
        ctx.strokeStyle = isFocused ? "rgba(233,237,238,0.62)" : "rgba(155,167,173,0.32)";
        ctx.lineWidth = 1.05;
        MP_CONTOURS.forEach(trace);
        ctx.fillStyle = isFocused ? "rgba(233,237,238,0.75)" : "rgba(155,167,173,0.4)";
        var nPts = mf.pts.length >> 1;
        for(var j = 0; j < nPts; j++){
          ctx.fillRect(ox + mf.pts[j*2]*inv*rw - 0.5, oy + mf.pts[j*2+1]*inv*rh - 0.5, 1, 1);
        }
      }
    }

    var lms = face.landmarks_preview || [];
    if(state.landmarkMode !== "off" && lms.length > 0){
      if(state.landmarkMode === "compact" || !meshSample){
        ctx.fillStyle = isFocused ? "rgba(233,237,238,0.85)" : "rgba(155,167,173,0.5)";
        for(var k = 0; k < lms.length; k++){
          ctx.beginPath();
          ctx.arc(ox + lms[k][0] * rw, oy + lms[k][1] * rh, isFocused ? 1.5 : 1.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if(lms.length >= 8 && face.gaze){
        var gx0 = ox + ((lms[6][0] + lms[7][0]) / 2) * rw;
        var gy0 = oy + ((lms[6][1] + lms[7][1]) / 2) * rh;
        var len = Math.max(18, bw * 0.24);
        ctx.strokeStyle = face.gaze.aversion_deg >= 22 ? "#f5a623" : "#56b4e9";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gx0, gy0);
        ctx.lineTo(gx0 + face.gaze.x * len, gy0 - face.gaze.y * len);
        ctx.stroke();
      }
    }

    var tag = face.person_id + (face.is_active_speaker ? " 发言" : "") + "  " + emo.label + " " + Math.round((face.emotion_confidence || 0) * 100) + "%";
    ctx.font = "700 11px monospace";
    var tw = Math.min(rw - 8, ctx.measureText(tag).width + 18);
    var lx = Math.max(ox + 4, Math.min(ox + rw - tw - 4, x1));
    var ly = Math.max(oy + 4, y1 - 22);
    ctx.fillStyle = face.is_active_speaker ? "#ffffff" : "rgba(13,16,18,0.85)";
    ctx.fillRect(lx, ly, tw, 18);
    ctx.fillStyle = emo.color;
    ctx.fillRect(lx, ly, 4, 18);
    ctx.fillStyle = face.is_active_speaker ? "#111518" : "#e9edee";
    ctx.fillText(tag, lx + 9, ly + 13, tw - 12);

    if(isFocused){
      var db = duchenneText(face.duchenne_label);
      var sub = "压力 " + Math.round(face.stress_score || 0) + "  负荷 " + Math.round(face.cognitive_load_score || 0) + (db ? "  " + db : "");
      ctx.font = "400 11px monospace";
      var sw = Math.min(rw - 8, ctx.measureText(sub).width + 12);
      var sx = Math.max(ox + 4, Math.min(ox + rw - sw - 4, x1));
      var sy = Math.min(oy + rh - 22, y2 + 4);
      ctx.fillStyle = "rgba(13,16,18,0.85)";
      ctx.fillRect(sx, sy, sw, 18);
      ctx.fillStyle = "#e9edee";
      ctx.fillText(sub, sx + 6, sy + 13, sw - 10);
    }
    ctx.restore();
  });
}

// Multi-Track Interactive SVG Timeline
var tlPlayheadEl = null;
function renderTimeline(){
  var p = resolveActivePerson(state.currentTime) || (SESSION.persons && SESSION.persons[0]);
  var box = document.getElementById("tl-svg-box");
  if(!p || !p.timeline || !p.timeline.length){
    box.innerHTML = '<div style="padding:24px;text-align:center;color:var(--mute)">暂无时间轴曲线数据</div>';
    return;
  }
  document.getElementById("tl-person-sub").textContent = "当前曲线：" + (p.display_name || p.person_id);
  var pts = p.timeline;
  var dur = Math.max(0.5, state.duration);
  var W = 1000, H = 140;
  var stride = Math.max(1, Math.floor(pts.length / 450));

  function buildPath(getter){
    var segs = [];
    for(var i = 0; i < pts.length; i += stride){
      var x = (pts[i].t / dur) * W;
      var y = H - 8 - (Math.max(0, Math.min(100, getter(pts[i]))) / 100) * (H - 16);
      segs.push((i === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1));
    }
    return segs.join(" ");
  }

  var stressPath = buildPath(function(pt){ return pt.stress_score || 0; });
  var cogPath = buildPath(function(pt){ return pt.cognitive_load_score || 0; });
  var valPath = buildPath(function(pt){ return ((pt.valence || 0) + 1) * 50; });

  var mePins = getFilteredMicros().map(function(m){
    var x = ((m.apex_t || 0) / dur) * W;
    return '<line x1="' + x.toFixed(1) + '" y1="4" x2="' + x.toFixed(1) + '" y2="' + (H - 4) + '" stroke="#c084fc" stroke-opacity="0.48" stroke-width="1.3" />';
  }).join("");

  var gridLines = [25, 50, 75].map(function(v){
    var y = H - 8 - (v / 100) * (H - 16);
    return '<line x1="0" y1="' + y.toFixed(1) + '" x2="' + W + '" y2="' + y.toFixed(1) + '" stroke="#262e33" stroke-dasharray="3,4" />';
  }).join("");

  box.innerHTML =
    '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">' +
      gridLines + mePins +
      '<path d="' + valPath + '" fill="none" stroke="#36c77c" stroke-width="1.5" stroke-opacity="0.85" />' +
      '<path d="' + cogPath + '" fill="none" stroke="#f5a623" stroke-width="1.6" />' +
      '<path d="' + stressPath + '" fill="none" stroke="#ef5b5b" stroke-width="1.8" />' +
      '<line id="tl-playhead" x1="0" y1="0" x2="0" y2="' + H + '" stroke="#ffffff" stroke-width="2" />' +
    '</svg>';
  tlPlayheadEl = document.getElementById("tl-playhead");
}

// 4-Layer Deep Psychological Report
function renderReport(){
  var rep = SESSION.report || {};
  var cb = congruenceBadge(rep.overall_congruence_score);
  var cred = rep.credibility_cue_assessment || {};

  function tsButtons(list){
    return (list || []).map(function(t){
      return '<button type="button" class="ts-chip num" data-jump="' + t + '">@' + fmtTime(t) + '</button>';
    }).join("");
  }

  function renderThoughtList(items, badgeCls){
    if(!items || !items.length) return '<div style="color:var(--mute);font-size:12px">暂无条目</div>';
    return items.map(function(it){
      return (
        '<div class="insight-item">' +
          '<div style="display:flex;justify-content:space-between;gap:8px;align-items:baseline">' +
            '<b style="color:var(--ink);font-size:13px">' + esc(it.title) + '</b>' +
            '<span class="badge ' + badgeCls + '">' + esc(CONF_ZH[it.confidence] || it.confidence || "") + '</span>' +
          '</div>' +
          '<p class="prose" style="margin-top:5px;font-size:12.5px">' + esc(it.detail) + '</p>' +
          '<div style="margin-top:4px">' + tsButtons(it.timestamps) + '</div>' +
        '</div>'
      );
    }).join("");
  }

  function renderMoments(title, list, color){
    if(!list || !list.length) return "";
    return (
      '<div style="margin-top:12px">' +
        '<div style="font-size:12px;font-weight:700;color:' + color + ';margin-bottom:4px">' + title + '</div>' +
        list.map(function(m){
          return '<button type="button" class="moment-btn" data-jump="' + Math.max(0, (m.timestamp || 0) - 0.4) + '">' +
            '<span class="num" style="color:var(--info);font-size:11px">' + fmtTime(m.timestamp) + '<br><span style="color:var(--dim)">' + esc(m.person_id || "") + '</span></span>' +
            '<span><b style="display:block;font-size:12px;color:var(--ink)">' + esc(m.label) + '</b><span style="font-size:11.5px;color:var(--dim)">' + esc(m.evidence) + '</span></span>' +
          '</button>';
        }).join("") +
      '</div>'
    );
  }

  var profilesHtml = Object.keys(rep.per_person_profiles || {}).map(function(pid){
    return '<div style="display:grid;grid-template-columns:72px 1fr;gap:10px;padding:6px 0;border-top:1px solid var(--line);font-size:12px"><b style="color:var(--ink)">' + esc(personNameMap[pid] || pid) + '</b><span style="color:var(--ink-2);line-height:1.65">' + esc(rep.per_person_profiles[pid]) + '</span></div>';
  }).join("");

  var root = document.getElementById("report-root");
  root.innerHTML =
    '<div class="panel-head"><div class="panel-title">四层深度心理与可信度洞察报告</div><span class="panel-sub num">' + esc(rep.model_name || rep.provider || "") + '</span></div>' +
    '<div class="report-grid">' +
      '<div class="report-pane">' +
        '<div class="kpi-row"><div class="kpi-top"><span>言行一致性 · <b style="color:' + cb.color + '">' + cb.text + '</b></span><span class="kpi-val num">' + Math.round(rep.overall_congruence_score || 0) + '</span></div><div class="kpi-bar"><div style="width:' + Math.min(100, rep.overall_congruence_score || 0) + '%;background:' + cb.color + '"></div></div></div>' +
        '<div class="kpi-row"><div class="kpi-top"><span>平均压力指数</span><span class="kpi-val num">' + Math.round(rep.overall_stress_score || 0) + '</span></div><div class="kpi-bar"><div style="width:' + Math.min(100, rep.overall_stress_score || 0) + '%;background:var(--crit)"></div></div></div>' +
        '<div class="kpi-row"><div class="kpi-top"><span>平均认知负荷</span><span class="kpi-val num">' + Math.round(rep.overall_cognitive_load || 0) + '</span></div><div class="kpi-bar"><div style="width:' + Math.min(100, rep.overall_cognitive_load || 0) + '%;background:var(--warn)"></div></div></div>' +
        '<p style="margin-top:14px;font-size:11px;color:var(--mute);line-height:1.6">' + esc(rep.disclaimer || "") + '</p>' +
      '</div>' +
      '<div class="report-pane">' +
        '<div class="layer-title">第一层 · 表层情绪脉络与人物画像</div>' +
        '<p class="prose">' + esc(rep.emotional_arc_summary || "") + '</p>' +
        (rep.inner_monologue_summary ? '<div class="mind-summary-box"><div style="font-size:11px;font-weight:700;color:var(--alt);margin-bottom:4px">核心读心总括</div><p class="prose" style="color:var(--ink)">' + esc(rep.inner_monologue_summary) + '</p></div>' : '') +
        (profilesHtml ? '<div style="margin-top:12px">' + profilesHtml + '</div>' : '') +
      '</div>' +
    '</div>' +
    '<div class="cards-2col">' +
      '<div class="insight-card"><div class="layer-title">第二层 · 深层潜台词与言行不一破绽</div>' + renderThoughtList(rep.inferred_thoughts_and_subtext, "badge-info") + '</div>' +
      '<div class="insight-card"><div class="layer-title">第三层 · 心理防御机制与核心诉求</div>' + renderThoughtList(rep.defense_mechanisms_and_needs, "badge-alt") + '</div>' +
      '<div class="insight-card"><div class="layer-title">第四层 · 关键陈述可信度评估</div>' +
        '<p class="prose" style="font-size:12.5px">' + esc(cred.summary || "") + '</p>' +
        renderMoments("显著言行反差点", cred.key_incongruence_moments, "var(--crit)") +
        renderMoments("高度一致自然点", cred.high_congruence_moments, "var(--ok)") +
        ((cred.benign_alternatives || []).length ? '<div style="margin-top:12px;font-size:11.5px;color:var(--dim)"><b>良性/非欺骗性替代解释：</b>' + cred.benign_alternatives.map(esc).join("；") + '</div>' : '') +
      '</div>' +
    '</div>';

  root.querySelectorAll("[data-jump]").forEach(function(btn){
    btn.addEventListener("click", function(){
      seekTo(Number(btn.getAttribute("data-jump")) || 0, true);
      window.scrollTo({top: 0, behavior: "smooth"});
    });
  });
}

// Synchronized Highlight & Scroll Engine ("歌词同步")
function scrollIntoCenter(container, el){
  if(!container || !el) return;
  var target = el.offsetTop - container.offsetTop - container.clientHeight / 2 + el.clientHeight / 2;
  container.scrollTo({top: Math.max(0, target), behavior: "smooth"});
}

function syncAllToTime(t, forceScroll){
  state.currentTime = Math.max(0, Math.min(state.duration, t));
  var pct = (state.currentTime / Math.max(0.01, state.duration)) * 100;
  document.getElementById("scrub-fill").style.width = pct + "%";
  document.getElementById("scrub-thumb").style.left = pct + "%";
  document.getElementById("time-readout").textContent = fmtTime(state.currentTime) + " / " + fmtTime(state.duration);
  if(tlPlayheadEl){
    var x = (state.currentTime / Math.max(0.01, state.duration)) * 1000;
    tlPlayheadEl.setAttribute("x1", x.toFixed(1));
    tlPlayheadEl.setAttribute("x2", x.toFixed(1));
  }

  drawHud();
  updateLiveAuPanel(state.currentTime);

  // 1. Active utterance
  var utts = getFilteredUtterances();
  var uActive = null;
  for(var i = 0; i < utts.length; i++){
    if(state.currentTime >= utts[i].start_t && state.currentTime <= utts[i].end_t){ uActive = utts[i].id; break; }
  }
  if(uActive !== state.activeUttId || forceScroll){
    state.activeUttId = uActive;
    var uPane = document.getElementById("utt-pane");
    var activeEl = null;
    uPane.querySelectorAll(".card").forEach(function(el){
      var id = el.getAttribute("data-utt-id");
      var isA = id === uActive;
      var end = Number(el.getAttribute("data-end")) || 0;
      el.classList.toggle("active", isA);
      el.classList.toggle("past", !isA && state.currentTime > end);
      if(isA) activeEl = el;
    });
    if(activeEl && state.autoFollow && (forceScroll || Date.now() - state.lastManualUtt > 4500)){
      scrollIntoCenter(uPane, activeEl);
    }
  }

  // 2. Active real-time mind-stream card (matches MindStreamColumn.tsx exact rule)
  var minds = getFilteredMind();
  var mActive = null;
  for(var j = 0; j < minds.length; j++){
    if(state.currentTime >= minds[j].start_t && state.currentTime <= minds[j].end_t){ mActive = minds[j].id; break; }
  }
  if(!mActive){
    var latest = null;
    for(var k = 0; k < minds.length; k++){
      if(minds[k].start_t <= state.currentTime + 0.25) latest = minds[k];
    }
    if(latest && (state.currentTime - latest.end_t) <= 6.5) mActive = latest.id;
  }
  if(mActive !== state.activeMindId || forceScroll){
    state.activeMindId = mActive;
    var mPane = document.getElementById("mind-pane");
    var mEl = null;
    mPane.querySelectorAll(".card").forEach(function(el){
      var id = el.getAttribute("data-mind-id");
      var isA = id === mActive;
      var end = Number(el.getAttribute("data-end")) || 0;
      el.classList.toggle("active", isA);
      el.classList.toggle("past", !isA && state.currentTime > end);
      if(isA) mEl = el;
    });
    if(mEl && state.autoFollow && (forceScroll || Date.now() - state.lastManualMind > 4500)){
      scrollIntoCenter(mPane, mEl);
    }
  }

  // 3. Active micro-expression card
  var micros = getFilteredMicros();
  var meActive = null;
  for(var r = 0; r < micros.length; r++){
    if(state.currentTime >= (micros[r].onset_t - 0.35) && state.currentTime <= (micros[r].offset_t + 0.65)){
      meActive = micros[r].id; break;
    }
  }
  if(meActive !== state.activeMeId || forceScroll){
    state.activeMeId = meActive;
    var mePane = document.getElementById("me-pane");
    var meEl = null;
    mePane.querySelectorAll(".me-card").forEach(function(el){
      var isA = el.getAttribute("data-me-id") === meActive;
      el.classList.toggle("active", isA);
      if(isA) meEl = el;
    });
    if(meEl && state.autoFollow && (forceScroll || Date.now() - state.lastManualMe > 4500)){
      scrollIntoCenter(mePane, meEl);
    }
  }
}

function seekTo(t, autoPlay){
  var clamped = Math.max(0, Math.min(state.duration, t));
  if(hasVideo){
    videoEl.currentTime = clamped;
    if(autoPlay && videoEl.paused){ videoEl.play().catch(function(){}); }
  }
  syncAllToTime(clamped, true);
}

// Transport & Controls Wiring
function togglePlay(){
  if(!hasVideo) return;
  if(videoEl.paused) videoEl.play().catch(function(){});
  else videoEl.pause();
}
document.getElementById("btn-play").addEventListener("click", togglePlay);
videoEl.addEventListener("click", togglePlay);
videoEl.addEventListener("play", function(){
  state.playing = true;
  document.getElementById("btn-play").textContent = "❚❚ 暂停";
});
videoEl.addEventListener("pause", function(){
  state.playing = false;
  document.getElementById("btn-play").textContent = "▶ 播放";
});
videoEl.addEventListener("ended", function(){
  state.playing = false;
  document.getElementById("btn-play").textContent = "▶ 重播";
});
videoEl.addEventListener("loadedmetadata", function(){
  if(videoEl.duration && isFinite(videoEl.duration)) state.duration = Math.max(state.duration, videoEl.duration);
  drawHud();
});
videoEl.addEventListener("timeupdate", function(){ syncAllToTime(videoEl.currentTime, false); });

// Smooth 15-30Hz animation loop while playing
var lastRaf = 0;
function rafTick(now){
  if(hasVideo && !videoEl.paused && now - lastRaf >= 50){
    lastRaf = now;
    syncAllToTime(videoEl.currentTime, false);
  }
  requestAnimationFrame(rafTick);
}
requestAnimationFrame(rafTick);

document.getElementById("btn-step-back").addEventListener("click", function(){ if(hasVideo) videoEl.pause(); seekTo(state.currentTime - 0.2, false); });
document.getElementById("btn-step-fwd").addEventListener("click", function(){ if(hasVideo) videoEl.pause(); seekTo(state.currentTime + 0.2, false); });

document.querySelectorAll("#rate-seg button").forEach(function(btn){
  btn.addEventListener("click", function(){
    var r = Number(btn.getAttribute("data-rate")) || 1;
    videoEl.playbackRate = r;
    document.querySelectorAll("#rate-seg button").forEach(function(b){ b.setAttribute("aria-pressed", String(b === btn)); });
  });
});

document.getElementById("btn-hud").addEventListener("click", function(){
  state.showHud = !state.showHud;
  this.setAttribute("aria-pressed", String(state.showHud));
  drawHud();
});

document.querySelectorAll("#lm-seg button").forEach(function(btn){
  btn.addEventListener("click", function(){
    state.landmarkMode = btn.getAttribute("data-lm") || "compact";
    document.querySelectorAll("#lm-seg button").forEach(function(b){ b.setAttribute("aria-pressed", String(b === btn)); });
    if(state.landmarkMode === "mesh478") ensureMesh478();
    drawHud();
  });
});

document.getElementById("btn-fs").addEventListener("click", function(){
  var el = document.getElementById("stage-wrap");
  if(!document.fullscreenElement){ (el.requestFullscreen || el.webkitRequestFullscreen || function(){}).call(el); }
  else { (document.exitFullscreen || document.webkitExitFullscreen || function(){}).call(document); }
});

document.getElementById("btn-autofollow").addEventListener("click", function(){
  state.autoFollow = !state.autoFollow;
  this.setAttribute("aria-pressed", String(state.autoFollow));
});

document.querySelectorAll("#left-view-seg button").forEach(function(btn){
  btn.addEventListener("click", function(){
    var v = btn.getAttribute("data-view") || "both";
    state.leftView = v;
    document.querySelectorAll("#left-view-seg button").forEach(function(b){ b.setAttribute("aria-pressed", String(b === btn)); });
    var split = document.getElementById("left-split");
    var up = document.getElementById("utt-pane"), mp = document.getElementById("mind-pane");
    split.classList.toggle("single", v !== "both");
    up.style.display = (v === "both" || v === "utt") ? "" : "none";
    mp.style.display = (v === "both" || v === "mind") ? "" : "none";
  });
});

// Pause auto-scroll briefly when user scrolls manually
document.getElementById("utt-pane").addEventListener("wheel", function(){ state.lastManualUtt = Date.now(); }, {passive:true});
document.getElementById("mind-pane").addEventListener("wheel", function(){ state.lastManualMind = Date.now(); }, {passive:true});
document.getElementById("me-pane").addEventListener("wheel", function(){ state.lastManualMe = Date.now(); }, {passive:true});

// Scrubber drag & click + Timeline drag & click
function bindScrub(el){
  var dragging = false;
  function pick(ev){
    var rect = el.getBoundingClientRect();
    var ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    seekTo(ratio * state.duration, false);
  }
  el.addEventListener("pointerdown", function(ev){ dragging = true; el.setPointerCapture(ev.pointerId); pick(ev); });
  el.addEventListener("pointermove", function(ev){ if(dragging) pick(ev); });
  el.addEventListener("pointerup", function(){ dragging = false; });
}
bindScrub(document.getElementById("scrub-track"));
bindScrub(document.getElementById("tl-svg-box"));

// Render anomaly pins on video scrubber
(function renderScrubPins(){
  var dur = Math.max(0.5, state.duration);
  document.getElementById("scrub-pins").innerHTML = (SESSION.micro_expressions || []).map(function(m){
    var pct = ((m.apex_t || 0) / dur) * 100;
    return '<span class="scrub-pin" style="left:' + pct.toFixed(2) + '%"></span>';
  }).join("");
})();

// Keyboard shortcuts
window.addEventListener("keydown", function(ev){
  if(ev.target && /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
  if(ev.code === "Space"){ ev.preventDefault(); togglePlay(); }
  else if(ev.code === "ArrowLeft"){ ev.preventDefault(); seekTo(state.currentTime - 0.5, false); }
  else if(ev.code === "ArrowRight"){ ev.preventDefault(); seekTo(state.currentTime + 0.5, false); }
  else if(ev.key === "f" || ev.key === "F"){ document.getElementById("btn-fs").click(); }
  else if(ev.key === "h" || ev.key === "H"){ document.getElementById("btn-hud").click(); }
  else if(ev.key === "Escape"){ document.getElementById("lightbox").classList.remove("open"); }
});

window.addEventListener("resize", drawHud);

// Initial render
renderHeader();
renderSpeakerBar();
renderLeftLists();
renderMicroList();
renderTimeline();
renderReport();
syncAllToTime(0, false);
})();
</script>
"""
