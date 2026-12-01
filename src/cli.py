"""`starfarm` command line — the same commands on macOS, Windows and Linux.

    uv run starfarm demo        # no Docker: in-memory database, opens the browser
    uv run starfarm env         # create .env with a random SECRET_KEY and admin password
    uv run starfarm serve       # development server (needs MongoDB + Redis: `docker compose up -d mongodb redis`)
    uv run starfarm serve --prod --workers 2
    uv run starfarm research    # AgriSignal Streamlit research dashboard
    uv run starfarm check       # show which optional features are installed
    uv run starfarm llm-check   # test every configured LLM provider (CONDUCTOR_*, fallbacks)
"""
from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Default web port (override with --port or STARFARM_PORT in .env).
DEFAULT_PORT = int(os.getenv("STARFARM_PORT", "8081"))


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


_READY = threading.Event()


def _wait_ready_then_open(url: str, proc, timeout: float = 300.0) -> None:
    """Open the browser only once /healthz answers.

    The first start after installing can take 10-30 s on a Mac (Python compiles
    every module and macOS scans each new native library); opening the browser
    after a fixed delay showed "ERR_CONNECTION_REFUSED".
    """
    import time
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return                      # reported by _uvicorn() once the process has exited
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=2) as r:
                if r.status == 200:
                    _READY.set()
                    print(f"\n  Starfarm is ready / đã sẵn sàng: {url}  ({time.time() - t0:.0f}s)\n", flush=True)
                    if not os.getenv("STARFARM_NO_BROWSER"):
                        webbrowser.open(url)
                    return
        except Exception:
            pass
        time.sleep(0.5)
    print(f"\n  !! Still not answering after {timeout:.0f}s. Open {url} by hand.\n", file=sys.stderr)


def cmd_env(args) -> int:
    env_path = ROOT / ".env"
    if env_path.exists() and not args.force:
        print(f".env already exists at {env_path} (use --force to overwrite).")
        return 0
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    admin_pw = secrets.token_urlsafe(12)
    values = {
        "SECRET_KEY": secrets.token_urlsafe(48),
        "ADMIN_PASSWORD": admin_pw,
        "STARFARM_ENV": args.mode,
    }
    lines = []
    for line in template.splitlines():
        key = line.split("=", 1)[0].strip()
        lines.append(f"{key}={values[key]}" if key in values and not line.lstrip().startswith("#") else line)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    print(f"Created {env_path}\n  STARFARM_ENV   = {args.mode}\n  ADMIN_USERNAME = admin\n"
          f"  ADMIN_PASSWORD = {admin_pw}   <- keep this somewhere safe")
    return 0


def _uvicorn(env: dict, host: str, port: int, reload: bool, workers: int,
             open_browser: bool = False) -> int:
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--host", host, "--port", str(port)]
    if reload:
        cmd.append("--reload")
    elif workers > 1:
        cmd += ["--workers", str(workers)]
    if env.get("STARFARM_ENV") == "production":
        cmd += ["--proxy-headers", "--forwarded-allow-ips", os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1")]
    print("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
    if open_browser:
        url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
        threading.Thread(target=_wait_ready_then_open, args=(url, proc), daemon=True).start()
    try:
        rc = proc.wait()
        if open_browser and rc != 0 and not _READY.is_set():
            print("\n  !! The server stopped before it was ready - see the error above.\n"
                  "  !! Server đã dừng trước khi sẵn sàng - xem dòng lỗi phía trên.\n"
                  "     Send a screenshot of those lines / chụp màn hình các dòng đó để được hỗ trợ.\n",
                  file=sys.stderr)
        return rc
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


STD_EXTRAS = ["--extra", "llm", "--extra", "translate", "--extra", "research"]


def _find_uv() -> str | None:
    import shutil
    for cand in (shutil.which("uv"), Path.home() / ".local" / "bin" / "uv",
                 Path.home() / ".cargo" / "bin" / "uv"):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def _relaunch_with_uv() -> int | None:
    """Wrong/empty Python environment: install into starfarm/.venv with uv and rerun there.

    Returns the exit code of the relaunched command, or None when uv is unavailable.
    """
    uv = _find_uv()
    if not uv or os.getenv("STARFARM_NO_RELAUNCH"):
        return None
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}
    env["STARFARM_NO_RELAUNCH"] = "1"          # never loop
    print("\n>> This Python environment has no Starfarm packages. Installing them into "
          "starfarm/.venv with uv and starting again...\n", file=sys.stderr)
    rc = subprocess.call([uv, "sync", *STD_EXTRAS], cwd=ROOT, env=env)
    if rc != 0:
        return rc
    try:
        return subprocess.call([uv, "run", "--no-sync", "starfarm", *sys.argv[1:]], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 0


def _preflight_ok() -> bool:
    sys.path.insert(0, str(ROOT))
    from src.core.preflight import PreflightError, check, missing_packages
    try:
        check()
        return True
    except PreflightError as e:
        if missing_packages():
            rc = _relaunch_with_uv()
            if rc is not None:
                raise SystemExit(rc)
        print(e.code, file=sys.stderr)
        return False


def _starfarm_version_on(port: int) -> str | None:
    """Version of a Starfarm server already listening on this port, else None."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
            data = json.loads(r.read().decode("utf-8"))
            return str(data["version"]) if data.get("status") in ("ok", "error") and "version" in data else None
    except Exception:
        return None


def _stop_port(port: int) -> bool:
    """Stop whatever listens on 127.0.0.1:port (macOS/Linux, via lsof). True when the port is free."""
    import shutil
    import signal
    import time
    if not shutil.which("lsof"):
        return _port_free(port)
    out = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
    for pid in {int(x) for x in out.split() if x.strip().isdigit()}:
        if pid != os.getpid():
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
    for _ in range(40):
        if _port_free(port):
            return True
        time.sleep(0.25)
    return _port_free(port)


def _current_version() -> str:
    sys.path.insert(0, str(ROOT))
    try:
        from src.version import VERSION
        return VERSION
    except Exception:
        return "?"


def cmd_demo(args) -> int:
    if not _preflight_ok():
        return 1
    env = {**os.environ, "STARFARM_ENV": "demo"}
    env.setdefault("NER_PRELOAD", "false")
    port = args.port
    version = _current_version()
    if not _port_free(port):
        running = _starfarm_version_on(port)
        if running is not None:
            # Usually an older Starfarm left running in another Terminal: the browser would
            # keep showing the old version. Replace it on the same port.
            print(f"  Another Starfarm (v{running}) is still running on port {port}. Stopping it so "
                  f"this version (v{version}) uses the same address...")
            print(f"  Starfarm cũ (v{running}) vẫn đang chạy ở cổng {port}: đang tắt để chạy bản v{version}.")
            _stop_port(port)
    if not _port_free(port):
        alt = next((p for p in range(port + 1, port + 50) if _port_free(p)), None)
        if alt is None:
            print(f"Port {port} is busy and no free port was found nearby.", file=sys.stderr)
            return 1
        print(f"  Port {port} is already in use (another program?). Using port {alt} instead.")
        port = alt
    url = f"http://127.0.0.1:{port}"
    print(f"\n  Starfarm v{version} demo -> {url}\n  login: admin / {env.get('ADMIN_PASSWORD', 'adminpassword')}"
          f"\n  The first start after installing can take up to a minute; the browser opens when ready."
          f"\n  Lần chạy đầu có thể mất đến 1 phút; trình duyệt sẽ tự mở khi server sẵn sàng."
          f"\n  (in-memory data: everything is lost when you stop the server with Ctrl+C)\n")
    return _uvicorn(env, "127.0.0.1", port, reload=False, workers=1, open_browser=True)


def cmd_stop(args) -> int:
    """Stop a Starfarm server on the given port (default: the configured port)."""
    port = args.port
    running = _starfarm_version_on(port)
    if running is None and _port_free(port):
        print(f"No server is running on port {port}.")
        return 0
    if running is None:
        print(f"Port {port} is used by another program (not Starfarm); not touching it.")
        return 1
    ok = _stop_port(port)
    print(f"Stopped Starfarm v{running} on port {port}." if ok else
          f"Could not stop the server on port {port}; close its Terminal window or press Ctrl+C there.")
    return 0 if ok else 1


def cmd_serve(args) -> int:
    if not _preflight_ok():
        return 1
    env = dict(os.environ)
    if args.prod:
        env["STARFARM_ENV"] = "production"
    host = args.host or ("0.0.0.0" if args.prod else "127.0.0.1")
    return _uvicorn(env, host, args.port, reload=not args.prod, workers=args.workers)


def cmd_research(args) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("The research dashboard needs the extra: uv sync --inexact --extra research")
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run",
                            str(ROOT / "research" / "streamlit_app.py")], cwd=ROOT)


def cmd_check(args) -> int:
    os.environ.setdefault("STARFARM_ENV", "demo")
    sys.path.insert(0, str(ROOT))
    from src.services.capabilities import report
    from src.core.preflight import problems
    for p in problems():
        print(f"  !! {p}")
    r = report()
    print(f"python={sys.version.split()[0]} mode={r['env']} storage={r['storage']}")
    for f in r["features"].values():
        print(f"  [{'x' if f['ok'] else ' '}] {f['label']}" + ("" if f["ok"] else f"   -> {f['hint']}"))
    return 0


def cmd_llm_check(args) -> int:
    """Probe every configured LLM provider end to end: /models, then one tiny completion."""
    import asyncio
    sys.path.insert(0, str(ROOT))
    from src.services import llm

    if not args.keep_breaker:
        llm.reset_state()          # a probe should test the providers, not a stale failure mark
    r = asyncio.run(llm.check_connection())
    n = len(r["attempts"])
    print(f"providers: {n} ({'primary only' if n == 1 else 'primary + ' + str(n - 1) + ' fallback'})")
    for a in r["attempts"]:
        mark = "OK  " if a["ok"] else "FAIL"
        print(f"  [{mark}] {a['provider']:<11} {a['api_base']}")
        print(f"         key {a['key'] or '<none>'}  model {a['model'] or '<unknown>'}  "
              f"{a['latency_ms']} ms")
        if a["ok"]:
            print(f"         reply {a['reply']!r}" + (f"  ({a['note']})" if a["note"] else ""))
        else:
            print(f"         error {a['error']}")
    if r["ok"]:
        served = "the primary provider" if r["provider"] == "primary" else r["provider"]
        print(f"\nstatus   : OK in {r['latency_ms']} ms — served by {served}")
        return 0
    print(f"\nstatus   : FAILED in {r['latency_ms']} ms — no provider could answer")
    print(f"error    : {r['error']}")
    if "CONDUCTOR_API_KEY" in r["error"] or "rejected" in r["error"]:
        print("\nSet the key in .env and retry:")
        print("  CONDUCTOR_API_KEY=sk-...")
    return 1


def main(argv=None) -> int:
    # .env is read by main.py at import; read it here too so the CLI sees the same values.
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    global DEFAULT_PORT
    DEFAULT_PORT = int(os.getenv("STARFARM_PORT", "8081"))   # .env is loaded now
    ap = argparse.ArgumentParser(prog="starfarm", description="Starfarm platform commands")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo", help="run without Docker (in-memory data)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.set_defaults(func=cmd_demo)
    p = sub.add_parser("serve", help="run with MongoDB + Redis")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default=None)
    p.add_argument("--prod", action="store_true", help="production mode (no reload, strict config)")
    p.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "1")))
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("env", help="create .env with random secrets")
    p.add_argument("--mode", choices=["development", "production"], default="development")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_env)
    p = sub.add_parser("research", help="AgriSignal Streamlit research dashboard")
    p.set_defaults(func=cmd_research)
    p = sub.add_parser("stop", help="stop a Starfarm server running on a port")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.set_defaults(func=cmd_stop)
    p = sub.add_parser("version", help="print the Starfarm version")
    p.set_defaults(func=lambda a: print(f"Starfarm v{_current_version()}  ({ROOT})") or 0)
    p = sub.add_parser("check", help="list installed optional features")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("llm-check", help="test the LLM endpoint(s) and API key from .env")
    p.add_argument("--keep-breaker", action="store_true",
                   help="keep the in-process failure marks instead of probing every provider")
    p.set_defaults(func=cmd_llm_check)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
