"""Safe loader for Modal credentials.

Never logs or returns secret values. Resolution order:

1. ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` already present in the environment.
2. A restricted env file (default ``~/.config/finval/modal.env``) containing::

       MODAL_TOKEN_ID=ak-...
       MODAL_TOKEN_SECRET=as-...

3. ``~/.modal.toml`` (handled directly by the Modal SDK / CLI).

The file is expected to be ``chmod 600``. If it is group/world readable we emit a
warning (but still do not print the contents).
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

DEFAULT_ENV_PATH = Path(
    os.environ.get("FINVAL_MODAL_ENV", "~/.config/finval/modal.env")
).expanduser()

REQUIRED_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        values[key.strip()] = value
    return values


def _check_permissions(path: Path) -> None:
    try:
        mode = path.stat().st_mode
    except OSError:
        return
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        print(
            f"[finval.secrets] WARNING: {path} is group/world readable. "
            f"Run: chmod 600 {path}",
            flush=True,
        )


def load_modal_env(path: str | Path | None = None, *, override: bool = False) -> bool:
    """Populate Modal token env vars from a restricted file if not already set.

    Returns True when both token variables are available afterwards.
    """

    if all(os.environ.get(k) for k in REQUIRED_KEYS) and not override:
        return True

    candidate = Path(path).expanduser() if path else DEFAULT_ENV_PATH
    if candidate.is_file():
        _check_permissions(candidate)
        values = _parse_env_file(candidate)
        for key in REQUIRED_KEYS:
            if values.get(key) and (override or not os.environ.get(key)):
                os.environ[key] = values[key]

    return all(os.environ.get(k) for k in REQUIRED_KEYS)


def modal_credentials_present() -> bool:
    """Whether credentials exist in the environment or the restricted file."""

    if all(os.environ.get(k) for k in REQUIRED_KEYS):
        return True
    if DEFAULT_ENV_PATH.is_file():
        return all(_parse_env_file(DEFAULT_ENV_PATH).get(k) for k in REQUIRED_KEYS)
    return False
