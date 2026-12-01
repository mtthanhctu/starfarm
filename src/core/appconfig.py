"""Central runtime configuration (read once from the environment / .env).

Three run modes, chosen with ``STARFARM_ENV``:

* ``demo``        — no Docker needed: MongoDB and Redis are replaced by in-process
                    fakes (mongomock-motor, fakeredis). Data is lost on restart.
                    A random SECRET_KEY is generated if none is set.
* ``development`` — real MongoDB/Redis (``make services`` starts them in Docker);
                    an insecure default SECRET_KEY is tolerated with a warning.
* ``production``  — real MongoDB/Redis; refuses to start without a strong
                    SECRET_KEY and a non-default admin password.
"""
from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass

logger = logging.getLogger("starfarm.config")

INSECURE_SECRET_KEYS = {"", "starfarm-super-secret-key-123456", "change-me"}
INSECURE_ADMIN_PASSWORDS = {"", "adminpassword", "admin", "change-me"}


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


class ConfigError(RuntimeError):
    """Raised at startup when the configuration is unsafe for the chosen mode."""


@dataclass(frozen=True)
class AppConfig:
    env: str
    storage: str              # "mongo" | "memory"
    secret_key: str
    secret_key_is_ephemeral: bool
    cookie_secure: bool
    session_ttl: int
    admin_username: str
    admin_password: str
    ner_preload: bool

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def is_demo(self) -> bool:
        return self.env == "demo"


def load_config() -> AppConfig:
    env = os.getenv("STARFARM_ENV", "development").strip().lower()
    if env not in ("demo", "development", "production"):
        raise ConfigError(f"STARFARM_ENV must be demo, development or production (got {env!r}).")

    storage = os.getenv("STARFARM_STORAGE", "memory" if env == "demo" else "mongo").strip().lower()
    if storage not in ("mongo", "memory"):
        raise ConfigError(f"STARFARM_STORAGE must be 'mongo' or 'memory' (got {storage!r}).")
    if env == "production" and storage == "memory":
        raise ConfigError("In-memory storage loses all data on restart; it is not allowed in production.")

    secret = os.getenv("SECRET_KEY", "").strip()
    ephemeral = False
    if secret in INSECURE_SECRET_KEYS or len(secret) < 32:
        if env == "production":
            raise ConfigError("SECRET_KEY is missing, a known default, or shorter than 32 characters. "
                              "Run `python3 src/cli.py env` (or `uv run starfarm env`) to generate one.")
        if env == "demo" or not secret:
            secret, ephemeral = secrets.token_urlsafe(48), True
            logger.warning("SECRET_KEY not set: using a random per-process key "
                           "(sessions end when the server restarts).")
        else:
            logger.warning("SECRET_KEY is weak or a known default. Acceptable for local development only.")

    admin_user = os.getenv("ADMIN_USERNAME", "admin").strip() or "admin"
    admin_pw = os.getenv("ADMIN_PASSWORD", "adminpassword")
    if env == "production" and admin_pw in INSECURE_ADMIN_PASSWORDS:
        raise ConfigError("ADMIN_PASSWORD is a known default. Set a strong password in .env.")

    return AppConfig(
        env=env,
        storage=storage,
        secret_key=secret,
        secret_key_is_ephemeral=ephemeral,
        cookie_secure=_bool("COOKIE_SECURE", env == "production"),
        session_ttl=int(os.getenv("SESSION_TTL_SECONDS", "1800")),
        admin_username=admin_user,
        admin_password=admin_pw,
        ner_preload=_bool("NER_PRELOAD", env != "demo"),
    )


_config: AppConfig | None = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reset_config() -> None:
    """Forget the cached configuration (tests)."""
    global _config
    _config = None
