"""The VLM only sees one selected crop; ad-hoc model IDs never drive assignment."""
from types import SimpleNamespace

import pytest

from backend.core.colab_worker import _review_crops


def fixture_events(tmp_path, scores):
    events = []
    for score in scores:
        name = f"peak-{score}.jpg"
        (tmp_path / name).touch()
        events.append(SimpleNamespace(id=f"evt-{score}", peak_z_score=score,
                                      apex_crop=name, cloud_vlm_note=None))
    return SimpleNamespace(micro_expressions=events, processing_stats={})


def test_top_eight_are_bound_to_their_actual_images(tmp_path):
    result = fixture_events(tmp_path, [3, 1, 9, 2, 8, 0, 10, 4, 6, 7, 5])
    (tmp_path / "peak-10.jpg").unlink()
    calls = []

    def infer(prompt, images, *, max_new_tokens):
        assert len(images) == 1
        calls.append(images[0].stem)
        return images[0].stem

    _review_crops(infer, result, tmp_path, "local-test")
    assert calls == [f"peak-{i}" for i in range(9, 1, -1)]
    for event in result.micro_expressions:
        score = event.peak_z_score
        assert event.cloud_vlm_note == (f"[local-test] peak-{score}" if 2 <= score <= 9 else None)
    assert result.processing_stats == {"colab_vlm_reviewed": 8, "colab_vlm_targets": 8}


@pytest.mark.parametrize("answers,expected,attempted", [
    (["  ", ValueError("decode"), "visible"], [None, None, "[local-test] visible"], 3),
    (["visible", RuntimeError("CUDA out of memory"), "unreached"], ["[local-test] visible", None, None], 2),
])
def test_partial_review_marks_only_successes(tmp_path, answers, expected, attempted):
    result = fixture_events(tmp_path, [2, 1, 0])
    calls = []

    def infer(*args, **kwargs):
        answer = answers[len(calls)]
        calls.append(True)
        if isinstance(answer, Exception):
            raise answer
        return answer

    _review_crops(infer, result, tmp_path, "local-test")
    assert [e.cloud_vlm_note for e in result.micro_expressions] == expected
    assert len(calls) == attempted
    assert result.processing_stats == {"colab_vlm_reviewed": 1, "colab_vlm_targets": 3}
