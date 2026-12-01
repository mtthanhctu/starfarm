import sys

from src.core import preflight


def test_preflight_passes_in_this_environment():
    assert preflight.problems() == []


def test_standalone_bson_package_is_detected(monkeypatch):
    real = preflight.importlib.util.find_spec

    def fake(name, *a, **k):
        if name == "bson.codec_options":
            return None          # the PyPI 'bson' package has no codec_options module
        return real(name, *a, **k)

    monkeypatch.setattr(preflight.importlib.util, "find_spec", fake)
    assert any("pip uninstall -y bson" in p for p in preflight.problems())


def test_unsupported_python_is_reported(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10, 0, "final", 0))
    assert any("not supported" in p for p in preflight.problems())


def test_foreign_virtualenv_is_named(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "other_project" / ".venv"))
    monkeypatch.setattr(preflight, "missing_packages", lambda: ["fastapi"])
    monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)
    msgs = preflight.problems()
    assert any("ANOTHER project" in m for m in msgs)
    assert "deactivate" in preflight.message(msgs) and "pip install bson" in preflight.message(msgs)


def test_own_virtualenv_is_not_foreign(monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(preflight.ROOT / ".venv"))
    assert preflight.foreign_env() is None
