import pytest

from tracer.settings import Settings


def test_models_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXTRACT_MODEL", "x/extract")
    monkeypatch.setenv("PLAN_MODEL", "x/plan")
    monkeypatch.setenv("ANSWER_MODEL", "x/answer")
    monkeypatch.setenv("HYDRADB_TOKEN", "t" * 32)
    s = Settings.from_env()
    assert (s.extract_model, s.plan_model, s.answer_model) == ("x/extract", "x/plan", "x/answer")


def test_missing_required_setting_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    # Set every other required var so the result does not depend on a local .env.
    monkeypatch.setenv("EXTRACT_MODEL", "x/extract")
    monkeypatch.setenv("PLAN_MODEL", "x/plan")
    monkeypatch.setenv("HYDRADB_TOKEN", "t" * 32)
    monkeypatch.setenv("ANSWER_MODEL", "")
    with pytest.raises(RuntimeError, match="ANSWER_MODEL"):
        Settings.from_env()
