"""All API tests run against disposable sessions and settings, including startup recovery."""
import pytest

from backend import config
from backend.api import routes_analysis
from backend.core import colab_runner, pipeline


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    for module in (config, routes_analysis, colab_runner, pipeline):
        monkeypatch.setattr(module, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(colab_runner, "_PENDING_DIR", tmp_path / "colab_pending")
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda: None)
    for name in ("GEMINI_API_KEY", "DASHSCOPE_API_KEY", "ARK_API_KEY", "ZHIPU_API_KEY",
                 "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
