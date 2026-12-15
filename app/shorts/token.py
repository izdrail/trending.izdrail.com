"""Resolve the server-only Shorts bearer. The optional file is bound to one private path."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import re
import stat
from typing import Mapping

_DATA_ROOT = Path('/data')
_PRIVATE_DIR = '.shorts-integration'
_FILENAME = 'token'
TOKEN_PATH = '/data/.shorts-integration/token'


def requested(env: Mapping[str, str]) -> bool:
    return env.get('SHORTS_STUDIO_ENABLED', '').lower() in ('1', 'true', 'yes')


def _trusted_dir(fd: int, mode_mask: int) -> bool:
    info = os.fstat(fd)
    return (stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not stat.S_IMODE(info.st_mode) & mode_mask)


@lru_cache(maxsize=1)
def _file_token() -> str:
    """No-follow opens, bounded exact-format read, no secret/path errors in logs or responses.

    The existing data root may be readable, but must be owned by the app's effective user
    and not group/other-writable. The credential directory and file are owner-only.
    Cache both success and failure for the process lifetime. Rotate by restart.
    """
    opened: list[int] = []
    try:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        root = os.open(_DATA_ROOT, dir_flags)
        opened.append(root)
        if not _trusted_dir(root, 0o022):
            return ''
        private = os.open(_PRIVATE_DIR, dir_flags, dir_fd=root)
        opened.append(private)
        if not _trusted_dir(private, 0o7077):
            return ''
        file = os.open(_FILENAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=private)
        opened.append(file)
        info = os.fstat(file)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) not in (0o400, 0o600) or info.st_size not in (64, 65)):
            return ''
        with os.fdopen(file, 'rb', closefd=False) as handle:
            data = handle.read(66)
        if not re.fullmatch(rb'[0-9a-f]{64}\n?', data):
            return ''
        return data.removesuffix(b'\n').decode('ascii')
    except OSError:
        return ''
    finally:
        for fd in reversed(opened):
            os.close(fd)


def resolve_token(env: Mapping[str, str]) -> str:
    direct = env.get('SHORTS_API_TOKEN', '')
    if 'SHORTS_API_TOKEN_FILE' not in env:
        return direct  # preserve prior env-only behavior without loading a file
    if not requested(env) or direct or env.get('SHORTS_API_TOKEN_FILE') != TOKEN_PATH:
        return ''
    return _file_token()


def loaded_file_token() -> str:
    """Redaction safety net only; do not read the file merely to format a log line."""
    return _file_token() if _file_token.cache_info().currsize else ''
