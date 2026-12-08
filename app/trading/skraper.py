"""In-process wrapper around the Skraper CLI (sokomishalov/skraper, Apache-2.0) installed in the image at SKRAPER_BIN.
It fetches public pages; any network can be blocked at any time, which callers treat as 'unavailable', not as an error."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import List

SKRAPER_BIN = os.environ.get("SKRAPER_BIN", "/usr/local/bin/skraper")
TIMEOUT_S = int(os.environ.get("SKRAPER_TIMEOUT", "90"))
NETWORKS = {"twitter", "telegram", "youtube", "tiktok", "reddit"}
_WROTE = re.compile(r"has been written to\s+(\S.*\.json)", re.I)


class SkraperError(Exception):
    pass


class SkraperUnavailable(SkraperError):
    """The binary is missing: the network is shown as unavailable."""


def available() -> bool:
    return os.path.isfile(SKRAPER_BIN) and os.access(SKRAPER_BIN, os.X_OK)


def run(network: str, path: str, limit: int = 25) -> List[dict]:
    """Run `skraper <network> <path> -n <limit> -t json` and return the raw post dicts."""
    if network not in NETWORKS:
        raise SkraperError("unsupported network")
    if not available():
        raise SkraperUnavailable("skraper binary not installed")
    limit = max(1, min(int(limit), 50))
    out = tempfile.mkdtemp(prefix="skr-")
    try:
        # argument list, never a shell: the path is data
        p = subprocess.run([SKRAPER_BIN, network, path, "-n", str(limit), "-t", "json", "-o", out],
                           capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        text = (p.stdout or "") + "\n" + (p.stderr or "")
        files = [os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs if f.lower().endswith(".json")]
        if not files:
            m = _WROTE.search(text)
            files = [m.group(1).strip()] if m and os.path.isfile(m.group(1).strip()) else []
        if not files:
            tail = [ln for ln in text.splitlines() if ln and not any(x in ln for x in ("Fetching", "%", "\u001b"))][-1:]
            raise SkraperError((tail[0] if tail else f"no output (exit {p.returncode})")[:200])
        raw = open(files[0], "rb").read().decode("utf-8", errors="ignore")
        data = json.loads(raw)
        return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
    except subprocess.TimeoutExpired:
        raise SkraperError("timed out")
    except json.JSONDecodeError:
        raise SkraperError("invalid json from skraper")
    finally:
        shutil.rmtree(out, ignore_errors=True)
