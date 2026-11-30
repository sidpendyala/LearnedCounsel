"""The demo page with a FakeLLM (no Ollama needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.llm
from src import orchestrator
from src.llm import FakeLLM
from tests.test_orchestrator import POST
from tests.test_v2 import v2_reply

APP = Path(__file__).resolve().parent.parent / "app.py"
V1, V2 = "v1 (router and skeptic; main evaluation)", "v2 (Scout, no router; tested on fresh posts)"


@pytest.fixture
def app(monkeypatch, tmp_path):
    used = {}

    def fake_client(cfg, cache_dir="cache/llm", **kwargs):
        used["cache_dir"] = cache_dir
        llm = FakeLLM(v2_reply)
        used["llm"] = llm
        return llm
    monkeypatch.setattr(src.llm, "client_from_config", fake_client)
    monkeypatch.setattr(orchestrator, "TRANSCRIPT_DIR", tmp_path / "transcripts")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.used, at.transcripts = used, tmp_path / "transcripts"
    return at


def text(at):
    return " ".join(str(e.value) for kind in ["markdown", "warning", "info", "caption", "title"] for e in at.get(kind))


def run_own_story(app, version):
    app.radio[0].set_value(version).run()
    app.radio[1].set_value("Write my own").run()
    app.text_area[0].set_value(POST)
    app.button[0].click().run()
    assert not app.exception


def test_page_shows_disclaimer_and_names(app):
    assert not app.exception
    t = text(app)
    assert "not legal advice" in t and "Siddharth Pendyala" in t and "Palash Doshi" in t


@pytest.mark.parametrize("version", [V1, V2])
def test_own_story_leaves_nothing_on_disk(app, version):
    run_own_story(app, version)
    assert app.used["cache_dir"] is None                 # no cache entry
    assert not app.transcripts.exists()                  # no transcript, not even a temporary one
    t = text(app)
    assert "Contact a tenant group." in t and "housing" in t and "<mark>" in t
    assert "LearnedCounsel did not save your story" in t


def test_demo_runs_the_chosen_version(app):
    run_own_story(app, V2)
    titles = [p["format"]["title"] for p in app.used["llm"].payloads]
    assert "B3Output" in titles and "RouterOutput" not in titles          # v2: Scout, no router
    assert "Scout's reading" in text(app)                                 # the Scout's change is shown
    run_own_story(app, V1)
    titles = [p["format"]["title"] for p in app.used["llm"].payloads]
    assert "RouterOutput" in titles and "B3Output" not in titles


def test_preset_uses_the_cache(app):
    app.button[0].click().run()
    assert not app.exception and app.used["cache_dir"] == "cache/llm"
