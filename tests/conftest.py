import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# App tests run in demo mode: in-memory MongoDB/Redis, no Docker needed.
os.environ.setdefault("STARFARM_ENV", "demo")
os.environ.setdefault("ADMIN_USERNAME", "admin")
os.environ.setdefault("ADMIN_PASSWORD", "adminpassword")
os.environ.setdefault("NER_PRELOAD", "false")
os.environ.setdefault("CONDUCTOR_API_BASE", "http://127.0.0.1:9/v1")   # closed port: LLM offline
