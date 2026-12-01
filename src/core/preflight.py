"""Stdlib-only environment check, run before any third-party import.

Turns the usual installation mistakes into one readable message instead of a
traceback. The most common ones seen in practice:

* running Starfarm with the Python environment (.venv) of ANOTHER project,
  which has none of Starfarm's packages;
* then trying `pip install bson`. That PyPI package is an unrelated,
  unmaintained project: it does not build on Python 3.14 and, when it does
  install, shadows the `bson` module that pymongo ships (MongoDB breaks).
  Installing packages one by one never fixes a wrong environment.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

MIN_PY, MAX_PY = (3, 11), (3, 14)          # supported: 3.11 - 3.14
ROOT = Path(__file__).resolve().parents[2]
CORE = ("fastapi", "uvicorn", "jinja2", "motor", "pymongo", "pandas", "sklearn")


class PreflightError(SystemExit):
    pass


def foreign_env() -> str | None:
    """Path of the active environment if it does not belong to this project."""
    prefix = Path(sys.prefix).resolve()
    if prefix == Path(sys.base_prefix).resolve():
        return None                                   # system / Homebrew Python, not a venv
    try:
        prefix.relative_to(ROOT)
        return None                                   # starfarm/.venv
    except ValueError:
        return str(prefix)


def missing_packages() -> list[str]:
    return [m for m in CORE if importlib.util.find_spec(m) is None]


def problems() -> list[str]:
    out: list[str] = []
    v = sys.version_info[:2]
    if not (MIN_PY <= v <= MAX_PY):
        out.append(f"Python {v[0]}.{v[1]} is not supported (use 3.11-3.14). "
                   f"`uv sync` picks a supported Python automatically.")
    missing = missing_packages()
    if missing:
        env = foreign_env()
        where = (f"the active environment belongs to ANOTHER project: {env}"
                 if env else f"this Python ({sys.executable}) has no Starfarm packages")
        out.append(f"Missing packages: {', '.join(missing)} - {where}.")
    if importlib.util.find_spec("bson") is not None and importlib.util.find_spec("pymongo") is not None:
        # pymongo's bson always ships codec_options.py; the standalone PyPI 'bson' does not.
        if importlib.util.find_spec("bson.codec_options") is None:
            out.append("The standalone PyPI package 'bson' is installed and hides pymongo's bson. "
                       "Remove it:  pip uninstall -y bson  &&  pip install --force-reinstall pymongo")
    return out


def message(found: list[str]) -> str:
    venv_hint = ("      deactivate                      # leave the other project's environment\n"
                 if os.getenv("VIRTUAL_ENV") and foreign_env() else "")
    return (
        "\nStarfarm cannot start / Starfarm chưa chạy được:\n"
        + "".join(f"  - {p}\n" for p in found)
        + "\n  FIX / CÁCH SỬA (macOS, Linux) - run in the starfarm folder / chạy trong thư mục starfarm:\n"
        + venv_hint
        + "      ./start_demo.sh                 # installs everything into starfarm/.venv, then starts\n"
        + "  Windows: double-click start_demo.bat\n\n"
        + "  Do NOT `pip install` packages one by one (and never `pip install bson`):\n"
        + "  KHÔNG cài lẻ từng gói bằng pip (tuyệt đối không `pip install bson`).\n"
    )


def check(exit_on_error: bool = True) -> list[str]:
    found = problems()
    if found and exit_on_error:
        raise PreflightError(message(found))
    return found
