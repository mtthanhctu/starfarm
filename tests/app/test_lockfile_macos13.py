"""uv.lock must stay installable on macOS 13 (Ventura) Apple silicon.

Reported on macOS 13: `uv sync --all-extras` failed because mlx 0.32 only ships
macOS 14+ wheels (torch >= 2.12, onnxruntime >= 1.24 and av >= 16 do the same).
Every locked package that publishes macOS wheels at all must publish one that a
macOS 13 arm64 machine can install for CPython 3.12 (the version uv picks).
"""
import re
import tomllib
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "uv.lock"
MAC, PY = (13, 0), 12


def mac_tags(fn):
    plat = fn[:-4].split("-")[-1]
    return [m for m in (re.match(r"macosx_(\d+)_(\d+)_(\w+)$", p) for p in plat.split(".")) if m]


def installable(fn):
    parts = fn[:-4].split("-")
    py, abi = parts[-3], parts[-2]
    py_ok = any(p in (f"cp3{PY}", "py3") or (abi == "abi3" and p.startswith("cp3") and int(p[3:]) <= PY)
                for p in py.split("."))
    if not py_ok or abi not in ("none", "abi3", f"cp3{PY}"):
        return False
    if fn.endswith("-any.whl"):
        return True
    return any(m[3] in ("arm64", "universal2") and (int(m[1]), int(m[2])) <= MAC for m in mac_tags(fn))


def test_every_macos_package_has_a_macos13_arm64_wheel():
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    bad = []
    for p in lock["package"]:
        wheels = [w["url"].rsplit("/", 1)[1] for w in p.get("wheels", [])]
        mac = [w for w in wheels if mac_tags(w)]
        if not mac or any(w.endswith("-any.whl") for w in wheels):
            continue                        # Linux/Windows-only fork, or pure Python
        if not any(installable(w) for w in wheels):
            bad.append(f"{p['name']} {p['version']}")
    assert not bad, "No macOS 13 arm64 / cp312 wheel for: " + ", ".join(bad)
