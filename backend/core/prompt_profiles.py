from __future__ import annotations

import base64
import json
import re
import tempfile
import uuid
import zlib
from pathlib import Path
from typing import Optional

from backend.config import DATA_DIR, load_settings, save_settings
from backend.schemas import PromptProfile

PROMPT_PROFILES_FILE = DATA_DIR / "prompt_profiles.json"

DEFAULT_TRACK_B_PROMPT = (
    "除精准逐句转写与说话人分离外，请同步作为客观多模态记录员，提取高置信的 B 路异常锚点：\n"
    "1. 副语言/声音异常：语速突变、反常起句停顿、明显吸气/叹气/吞咽、声线发紧颤抖、口误重复、音量骤降。\n"
    "2. 肢体与自我安抚微动作（结合低帧率画面）：摸鼻/摸脖子/摸脸/搓手/整理衣领、身体突然撤离后仰、抱臂防御、耸肩、坐姿突变、手势骤停。\n"
    "严格只记录确有发生的客观动作或声音，不要猜测心理动机。"
)

DEFAULT_STEP3_FORENSIC_PROMPT = (
    "你是一位严格的「客观 FACS 面部动作编码（微表情）与非言语行为取证官」。\n"
    "你将看到：1) 围绕异常时刻 t 前后 1 秒拼接的高清人脸时序网格图（每格左上角标有 #1..#6 与精确时间戳）；"
    "2) t 时刻的半身/全景语境帧；3) 前后 5 秒对话文本；4) MediaPipe 客观肌肉偏离基线数据。\n"
    "任务要求：\n"
    "1. 逐格追踪 #1 -> #6 的动态表情起止与切换（例如“#2 鼻翼轻皱闪现微厌恶 → #4 双唇紧抿压抑 → #5 嘴角拉起礼貌假笑覆盖”）。\n"
    "2. 明确区分杜氏真笑（眼周 AU6 联动鱼尾纹）与礼貌假笑（仅嘴角 AU12 拉扯）；严格排除正常说话张嘴构音假象。\n"
    "3. 结合全景语境帧确认手部/肩颈/躯干防御或安抚动作（若画面未入镜请写“未入镜”）。\n"
    "4. 只输出客观视觉与 FACS 取证结论，绝对不要在这一步提前脑补深层心理动机！"
)

DEFAULT_STEP4_MIND_READER_PROMPT = (
    "你是一位顶尖的「侦讯微表情侧写师与深层心理读心专家」。\n"
    "你拿到了整段视频按 0.1 秒对齐的完整多模态证据链：每个人的【全局个人常态基线】、【完整逐字稿】、【B 路声音与肢体异常】、"
    "【A 路肌肉偏离与异常僵直】以及【Step 3 高清 2×3 网格动态表情切换取证】。\n"
    "你的核心目标是：像真正看穿人物内心世界一样，大胆、锐利、直白地还原他当时脑子里的真实想法、内心 OS 与潜台词，"
    "同时严守「所有大胆推演必须绑定精确时间戳 + 个人基线偏离 + 跨模态矛盾证据（嘴上说的 vs 声音抖的 vs 脸上一闪而过的 vs 身体防御的）」！\n"
    "输出要求：\n"
    "1. 实时读心流（inner_monologue_stream）：按严格时间顺序与心理因果链，写出人物在每一个关键对话节点和沉默聆听瞬间「脑子里正在想什么」。"
    "用贴近真实人类内心的第一人称直白口吻（如“嘴上答应着，心里其实在想：‘他怎么又绕回这件事，先礼貌笑一下敷衍过去，别暴露我其实不想干’”），"
    "前后思绪必须有连贯递进逻辑（防御启动→试探→动摇→掩饰→松一口气），绝不是把底部总结拆碎照搬！\n"
    "2. 四层深层总结报告：\n"
    "   - 第一层：表层情绪基调与真实情绪弧线\n"
    "   - 第二层：深层潜台词、脑内真实想法与言行不一破绽\n"
    "   - 第三层：心理防御机制与核心真实诉求（防什么、怕暴露什么、真正想要什么）\n"
    "   - 第四层：关键陈述可信度评估（标注高/中/低置信度，并附客观良性替代解释）\n"
    "3. 拒绝温吞废话和空泛套话；敢于下精准判断，同时用证据说话、标明置信度。"
)

BUILTIN_PROFILES: list[PromptProfile] = [
    PromptProfile(
        id="mind_reader_pro",
        name="读心侧写师（默认推荐）",
        description="大胆直白的第一人称脑内 OS 推演 + 个人基线偏离 + 跨模态矛盾拆穿 + 实时因果思绪流",
        builtin=True,
        track_b_prompt=DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=DEFAULT_STEP4_MIND_READER_PROMPT,
    ),
    PromptProfile(
        id="forensic_interrogation",
        name="高压侦讯 / 破绽核查",
        description="刑侦审讯与情报研判口径，重点死盯回避、异常僵直、微压抑、认知负荷骤升与陈述漏洞",
        builtin=True,
        track_b_prompt=DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=(
            "你是一位资深情报研判与行为取证分析师。基于 0.1 秒对齐的个人基线、声音/肢体异常与 2×3 动态微表情取证，"
            "请以冷静、锐利的侦讯视角拆解人物在每一个时间节点的真实心理防线。\n"
            "重点追踪：1) 哪一刻被问到痛点导致异常僵直（freeze）或反常停顿；2) 哪一刻出现瞬时负面微表情后立刻被礼貌假笑掩盖；"
            "3) 哪句看似笃定的陈述伴随高认知负荷、视线回避或声线发紧。\n"
            "实时读心流（inner_monologue_stream）请按时间线还原人物的心理博弈过程（警戒→权衡措辞→试探对方知情程度→掩饰破绽），"
            "每条结论强制附精确时间戳、跨模态矛盾证据与置信度，禁止脱离证据臆造。"
        ),
    ),
    PromptProfile(
        id="negotiation_business",
        name="商务谈判 / 面试底牌",
        description="聚焦真实底线、虚张声势、犹豫松口瞬间、对报价/条件的真实态度与隐藏顾虑",
        builtin=True,
        track_b_prompt=DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=(
            "你是一位顶级商务谈判与高管面试行为顾问。请结合个人基线偏离、声音停顿、肢体防御与动态微表情切换，"
            "帮用户看穿对方的真实底牌与心理价位。\n"
            "重点拆解：1) 哪些承诺/自信表态是虚张声势（伴随微压抑、非杜氏假笑或音高漂移）；2) 听到哪个条件时内心其实已经松动或产生强烈抵触；"
            "3) 没说出口的核心顾虑、真实诉求与可突破的博弈筹码。\n"
            "实时读心流（inner_monologue_stream）请按时间顺序逐节点还原对方脑中的算盘与权衡过程，口吻直白犀利，每条均绑定时间戳与客观证据。"
        ),
    ),
    PromptProfile(
        id="relationship_social",
        name="亲密关系 / 社交潜台词",
        description="擅长直播连麦、双人对话与日常沟通，深挖口是心非、敷衍讨好、隐性委屈、好感与微妙敌意",
        builtin=True,
        track_b_prompt=DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=(
            "你是一位极其敏锐的人际关系与情感微行为观察大师。请结合说话人与旁听者的个人基线、语气起伏、肢体微动作与 2×3 表情切换链，"
            "精准还原对话中每个人「嘴上说的」和「心里真实感受」之间的落差。\n"
            "重点捕捉：口是心非的迁就与敷衍、假装不在乎背后的失落或吃醋、礼貌笑下面一闪而过的轻蔑/嫌弃、想试探对方又怕被拒绝的心理拉扯，"
            "以及旁听者在沉默聆听瞬间的真实内心吐槽！\n"
            "实时读心流（inner_monologue_stream）请用鲜活、一针见血的第一人称口吻按时间因果展开，让观众像开了弹幕读心一样看懂每一步心理变化，"
            "同时每条都绑定真实时间戳和表情/声音证据。"
        ),
    ),
    PromptProfile(
        id="academic_conservative",
        name="严谨学术 / 保守评估",
        description="严格遵循 Ekman FACS 与行为科学保守口径，克制措辞，以客观证据描述与替代解释为主",
        builtin=True,
        track_b_prompt=DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=(
            "你是一位严谨的行为心理学与 FACS 编码学者。请基于 0.1 秒对齐的个人基线、声学韵律、肢体微动作与视觉取证，"
            "用克制、客观、可复核的学术风格撰写分析报告。\n"
            "禁止过度戏剧化脑补；在实时思绪流（inner_monologue_stream）与四层报告中，均以“可能反映……心理状态/认知负荷”的表述，"
            "清晰列出正向证据、置信度与良性替代解释（如镜头紧张、正常回忆检索、个体习惯）。"
        ),
    ),
]

_BUILTIN_MAP: dict[str, PromptProfile] = {p.id: p for p in BUILTIN_PROFILES}


def _load_custom_overrides() -> dict[str, dict]:
    if not PROMPT_PROFILES_FILE.exists():
        return {}
    try:
        raw = json.loads(PROMPT_PROFILES_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def _save_custom_overrides(data: dict[str, dict]) -> None:
    PROMPT_PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=PROMPT_PROFILES_FILE.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(data, ensure_ascii=False, indent=2))
            f.close()
            tmp.replace(PROMPT_PROFILES_FILE)
        finally:
            tmp.unlink(missing_ok=True)


def list_prompt_profiles() -> tuple[list[PromptProfile], str]:
    """Return (all_profiles, active_profile_id), merging built-ins with user edits & custom slots."""
    overrides = _load_custom_overrides()
    result: list[PromptProfile] = []
    seen: set[str] = set()

    for bp in BUILTIN_PROFILES:
        ov = overrides.get(bp.id)
        if isinstance(ov, dict):
            merged = bp.model_dump()
            for k in ("name", "description", "track_b_prompt", "step3_forensic_prompt", "step4_mind_reader_prompt"):
                if isinstance(ov.get(k), str) and ov[k].strip():
                    merged[k] = ov[k]
            merged["builtin"] = True
            result.append(PromptProfile(**merged))
        else:
            result.append(bp.model_copy(deep=True))
        seen.add(bp.id)

    for pid, raw in overrides.items():
        if pid in seen or not isinstance(raw, dict):
            continue
        try:
            result.append(
                PromptProfile(
                    id=pid,
                    name=str(raw.get("name", "自定义方案")).strip()[:60] or "自定义方案",
                    description=str(raw.get("description", "")).strip()[:200],
                    builtin=False,
                    track_b_prompt=str(raw.get("track_b_prompt", DEFAULT_TRACK_B_PROMPT)),
                    step3_forensic_prompt=str(raw.get("step3_forensic_prompt", DEFAULT_STEP3_FORENSIC_PROMPT)),
                    step4_mind_reader_prompt=str(raw.get("step4_mind_reader_prompt", DEFAULT_STEP4_MIND_READER_PROMPT)),
                )
            )
        except Exception:
            continue

    cfg = load_settings()
    active_id = cfg.active_prompt_profile_id
    if not any(p.id == active_id for p in result):
        active_id = "mind_reader_pro"
    return result, active_id


def get_prompt_profile(profile_id: Optional[str] = None) -> PromptProfile:
    profiles, active_id = list_prompt_profiles()
    target = (profile_id or active_id or "mind_reader_pro").strip()
    for p in profiles:
        if p.id == target:
            return p
    return profiles[0]


def save_prompt_profile(profile: PromptProfile, *, activate: bool = False) -> PromptProfile:
    pid = re.sub(r"[^A-Za-z0-9_-]", "", profile.id.strip())[:48]
    if not pid:
        pid = f"custom_{uuid.uuid4().hex[:8]}"
    overrides = _load_custom_overrides()
    is_builtin = pid in _BUILTIN_MAP
    cleaned = PromptProfile(
        id=pid,
        name=profile.name.strip()[:60] or "自定义方案",
        description=profile.description.strip()[:200],
        builtin=is_builtin,
        track_b_prompt=profile.track_b_prompt.strip() or DEFAULT_TRACK_B_PROMPT,
        step3_forensic_prompt=profile.step3_forensic_prompt.strip() or DEFAULT_STEP3_FORENSIC_PROMPT,
        step4_mind_reader_prompt=profile.step4_mind_reader_prompt.strip() or DEFAULT_STEP4_MIND_READER_PROMPT,
    )
    overrides[pid] = cleaned.model_dump()
    _save_custom_overrides(overrides)
    if activate:
        set_active_prompt_profile(pid)
    return cleaned


def delete_prompt_profile(profile_id: str) -> tuple[list[PromptProfile], str]:
    overrides = _load_custom_overrides()
    if profile_id in _BUILTIN_MAP:
        # Resetting a built-in profile removes its user override cleanly
        overrides.pop(profile_id, None)
        _save_custom_overrides(overrides)
        return list_prompt_profiles()
    overrides.pop(profile_id, None)
    _save_custom_overrides(overrides)
    cfg = load_settings()
    if cfg.active_prompt_profile_id == profile_id:
        cfg.active_prompt_profile_id = "mind_reader_pro"
        save_settings(cfg)
    return list_prompt_profiles()


def set_active_prompt_profile(profile_id: str) -> str:
    profiles, _ = list_prompt_profiles()
    if not any(p.id == profile_id for p in profiles):
        raise ValueError(f"未找到 Prompt 方案: {profile_id}")
    cfg = load_settings()
    cfg.active_prompt_profile_id = profile_id
    save_settings(cfg)
    return profile_id


def encode_profile_share_code(profile: PromptProfile) -> str:
    """Encode a Prompt profile into a compact copy-pasteable share code (like game crosshair codes!)."""
    payload = {
        "n": profile.name,
        "d": profile.description,
        "b": profile.track_b_prompt,
        "f": profile.step3_forensic_prompt,
        "m": profile.step4_mind_reader_prompt,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"AFL-{b64}"


def decode_profile_share_code(code: str) -> PromptProfile:
    """Decode either an AFL-... share code OR raw JSON into a new custom PromptProfile."""
    s = code.strip()
    if not s:
        raise ValueError("分享码为空")
    if s.startswith("AFL-"):
        body = s[4:].strip()
        pad = "=" * ((4 - len(body) % 4) % 4)
        data = json.loads(zlib.decompress(base64.urlsafe_b64decode(body + pad)).decode("utf-8"))
        return PromptProfile(
            id=f"custom_{uuid.uuid4().hex[:8]}",
            name=str(data.get("n", "导入方案")).strip()[:60] or "导入方案",
            description=str(data.get("d", "")).strip()[:200],
            builtin=False,
            track_b_prompt=str(data.get("b", DEFAULT_TRACK_B_PROMPT)),
            step3_forensic_prompt=str(data.get("f", DEFAULT_STEP3_FORENSIC_PROMPT)),
            step4_mind_reader_prompt=str(data.get("m", DEFAULT_STEP4_MIND_READER_PROMPT)),
        )
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("分享码格式无效")
    return PromptProfile(
        id=f"custom_{uuid.uuid4().hex[:8]}",
        name=str(data.get("name", data.get("n", "导入方案"))).strip()[:60] or "导入方案",
        description=str(data.get("description", data.get("d", ""))).strip()[:200],
        builtin=False,
        track_b_prompt=str(data.get("track_b_prompt", data.get("b", DEFAULT_TRACK_B_PROMPT))),
        step3_forensic_prompt=str(data.get("step3_forensic_prompt", data.get("f", DEFAULT_STEP3_FORENSIC_PROMPT))),
        step4_mind_reader_prompt=str(data.get("step4_mind_reader_prompt", data.get("m", DEFAULT_STEP4_MIND_READER_PROMPT))),
    )
