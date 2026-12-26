from __future__ import annotations

import math

from backend.core.audio_analyzer import AudioAnalysisResult, RawUtterance
from backend.core.behavioral_engine import run_behavioral_analysis
from backend.core.llm_reasoner import build_heuristic_report, render_report_markdown
from backend.core.micro_expression import detect_micro_expressions_for_person
from backend.schemas import AcousticCue
from backend.tests.test_micro_expression import _make_frame


def test_multispeaker_asd_and_congruence_scoring() -> None:
    fps = 25.0
    p1_frames = []
    p2_frames = []

    for i in range(250):  # 10 seconds
        t = i / fps
        # Utterance 1 (1.0s - 4.0s): P1 speaks genuinely happy & nods
        if 1.0 <= t <= 4.0:
            p1_lip = 0.12 + 0.30 * abs(math.sin(t * 12.0))
            p1_pitch = 6.0 * math.sin(t * 5.0)  # nodding
            p1_frames.append(
                _make_frame(
                    t,
                    person_id="P1",
                    au_overrides={"AU12": 0.62, "AU6": 0.55},
                    bs_overrides={"mouthSmileLeft": 0.62, "mouthSmileRight": 0.62},
                    lip_openness=p1_lip,
                    valence=0.65,
                    arousal=0.35,
                    dominant="happiness",
                    pitch=p1_pitch,
                )
            )
            # P2 is listening silently with contempt reaction
            p2_frames.append(
                _make_frame(
                    t,
                    person_id="P2",
                    au_overrides={"AU14": 0.45},
                    lip_openness=0.02,
                    valence=-0.35,
                    dominant="contempt",
                )
            )
        # Utterance 2 (5.0s - 8.5s): P1 says affirmative positive statement
        # BUT exhibits negative valence, horizontal head shake, and a 200ms lip-press micro-expression!
        elif 5.0 <= t <= 8.5:
            p1_lip = 0.12 + 0.28 * abs(math.sin(t * 11.0))
            p1_yaw = 9.0 * math.sin(t * 5.5)  # head shake!
            ov = {"AU4": 0.42, "AU23_24": 0.08}
            if 155 <= i <= 160:  # ~6.2s - 6.4s micro-suppression spike
                ov["AU23_24"] = 0.68
            p1_frames.append(
                _make_frame(
                    t,
                    person_id="P1",
                    au_overrides=ov,
                    lip_openness=p1_lip,
                    valence=-0.45,
                    arousal=0.50,
                    dominant="anger",
                    yaw=p1_yaw,
                )
            )
            p2_frames.append(_make_frame(t, person_id="P2", lip_openness=0.02))
        else:
            p1_frames.append(_make_frame(t, person_id="P1", lip_openness=0.02))
            p2_frames.append(_make_frame(t, person_id="P2", lip_openness=0.02))

    micro_p1 = detect_micro_expressions_for_person("P1", p1_frames)
    micro_p2 = detect_micro_expressions_for_person("P2", p2_frames)

    audio = AudioAnalysisResult(
        has_audio=True,
        language="zh",
        utterances=[
            RawUtterance(
                index=1,
                start_t=1.0,
                end_t=4.0,
                text="是的，我对这个项目非常开心也很满意。",
                language="zh",
                acoustic=AcousticCue(
                    pitch_zscore=0.2,
                    pre_pause_sec=0.3,
                    internal_hesitation_ratio=0.03,
                    vocal_emotion="happy",
                ),
            ),
            RawUtterance(
                index=2,
                start_t=5.0,
                end_t=8.5,
                text="说实话，我绝对完全同意，没有任何问题，真的非常开心。",
                language="zh",
                acoustic=AcousticCue(
                    pitch_zscore=1.9,
                    pre_pause_sec=1.5,
                    internal_hesitation_ratio=0.22,
                    filler_words=["说实话"],
                    vocal_emotion="tense_fearful",
                ),
            ),
        ],
        acoustic_stress_timeline=[(i * 0.5, 0.2 if i < 10 else 0.75) for i in range(21)],
        voice_activity_intervals=[(1.0, 4.0), (5.0, 8.5)],
    )

    persons, utts, _, _ = run_behavioral_analysis(
        frames_by_person={"P1": p1_frames, "P2": p2_frames},
        micro_by_person={"P1": micro_p1, "P2": micro_p2},
        audio_result=audio,
        duration_sec=10.0,
        avatars={},
        total_sampled_frames=250,
    )

    assert len(persons) == 2
    assert len(utts) == 2

    # Active speaker should be P1 for both utterances; P2 should be captured as listener with contempt reaction on U1
    assert utts[0].speaker_id == "P1"
    assert "P2" in utts[0].listener_ids
    assert len(utts[0].listener_reactions) == 1
    assert utts[0].listener_reactions[0].person_id == "P2"

    # U1 (aligned happy + Duchenne + nod) must score much higher than U2 (positive text + anger + head shake + micro-suppression + hesitation)
    assert utts[0].congruence_score >= 80.0
    assert utts[0].credibility_cue_level == "high_congruence"

    assert utts[1].speaker_id == "P1"
    assert utts[1].head_gesture == "shake"
    assert utts[1].congruence_score < 52.0
    assert utts[1].credibility_cue_level == "notable_incongruence"
    assert utts[1].stress_score > utts[0].stress_score
    assert utts[1].cognitive_load_score > utts[0].cognitive_load_score
    assert any("摇头" in tag for tag in utts[1].evidence_tags)

    # Heuristic report & Markdown export should render cleanly
    report = build_heuristic_report(persons, utts, micro_p1 + micro_p2, 10.0)
    assert report.provider == "heuristic"
    assert len(report.inferred_thoughts_and_subtext) >= 1
    assert len(report.credibility_cue_assessment.key_incongruence_moments) >= 1
    md = render_report_markdown("测试对话", 10.0, persons, utts, micro_p1 + micro_p2, report)
    assert "AffectLens" in md and "言行一致性" in md


def test_dialogue_turn_splitting_and_voiceprint_bijection() -> None:
    from backend.core.audio_analyzer import _split_words_into_dialogue_turns

    # 1. Verify long Whisper segment gets split cleanly at a 0.7s pause between turns
    words = [
        {"start": 0.0, "end": 0.4, "word": "你"},
        {"start": 0.4, "end": 0.8, "word": "觉得"},
        {"start": 0.8, "end": 1.3, "word": "怎么样？"},
        # 0.7s inter-speaker pause!
        {"start": 2.0, "end": 2.4, "word": "我觉得"},
        {"start": 2.4, "end": 3.0, "word": "还可以。"},
    ]
    turns = _split_words_into_dialogue_turns(
        0.0,
        3.0,
        "你觉得怎么样？我觉得还可以。",
        words,
        pause_split_sec=0.45,
        max_turn_sec=8.5,
    )
    assert len(turns) == 2
    assert turns[0][2] == "你觉得怎么样？"
    assert turns[1][2] == "我觉得还可以。"

    # 2. Verify global Voice-Cluster <-> Visual-Person bijection prevents a silent laugh
    # from flipping Speaker A's speech to Speaker B!
    fps = 25.0
    p1_frames = []
    p2_frames = []
    for i in range(300):  # 12 seconds
        t = i / fps
        # Turn 1 (0.5-2.5s): V1 speaks, P1 lip moves
        # Turn 2 (3.0-5.0s): V2 speaks, P2 lip moves
        # Turn 3 (5.5-7.5s): V1 speaks, P1 lip moves
        # Turn 4 (8.0-10.0s): V1 speaks, BUT P2 laughs silently with HUGE mouth open while P1 turns slightly!
        if (0.5 <= t <= 2.5) or (5.5 <= t <= 7.5):
            p1_lip = 0.15 + 0.35 * abs(math.sin(t * 14.0))
            p2_lip = 0.02
        elif 3.0 <= t <= 5.0:
            p1_lip = 0.02
            p2_lip = 0.15 + 0.35 * abs(math.sin(t * 13.0))
        elif 8.0 <= t <= 10.0:
            # Silent laugh trap: P2 opens mouth wider than P1 during V1's 3rd utterance!
            p1_lip = 0.10 + 0.05 * abs(math.sin(t * 10.0))
            p2_lip = 0.25 + 0.20 * abs(math.sin(t * 9.0))
        else:
            p1_lip = 0.02
            p2_lip = 0.02

        p1_frames.append(_make_frame(t, person_id="P1", lip_openness=p1_lip))
        p2_frames.append(_make_frame(t, person_id="P2", lip_openness=p2_lip))

    audio = AudioAnalysisResult(
        has_audio=True,
        language="zh",
        utterances=[
            RawUtterance(index=1, start_t=0.5, end_t=2.5, text="第一句女声", language="zh", voice_cluster_id="V1", acoustic=AcousticCue()),
            RawUtterance(index=2, start_t=3.0, end_t=5.0, text="第二句男声", language="zh", voice_cluster_id="V2", acoustic=AcousticCue()),
            RawUtterance(index=3, start_t=5.5, end_t=7.5, text="第三句女声", language="zh", voice_cluster_id="V1", acoustic=AcousticCue()),
            RawUtterance(index=4, start_t=8.0, end_t=10.0, text="第四句女声男生在笑", language="zh", voice_cluster_id="V1", acoustic=AcousticCue()),
        ],
        acoustic_stress_timeline=[],
        voice_activity_intervals=[(0.5, 2.5), (3.0, 5.0), (5.5, 7.5), (8.0, 10.0)],
    )

    persons, utts, _, _ = run_behavioral_analysis(
        frames_by_person={"P1": p1_frames, "P2": p2_frames},
        micro_by_person={"P1": [], "P2": []},
        audio_result=audio,
        duration_sec=12.0,
        avatars={},
        total_sampled_frames=300,
        display_names={"P1": "左边女生", "P2": "右边男生"},
    )
    assert [p.display_name for p in persons] == ["左边女生", "右边男生"]
    assert utts[0].speaker_id == "P1"
    assert utts[1].speaker_id == "P2"
    assert utts[2].speaker_id == "P1"
    # Even during P2's silent laugh, global V1->P1 bijection keeps Turn 4 on P1!
    assert utts[3].speaker_id == "P1"
