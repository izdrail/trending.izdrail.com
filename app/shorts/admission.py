"""Bound the single-admin Shorts application surface before work is admitted."""
from __future__ import annotations

from collections import defaultdict, deque
from math import ceil
from threading import Lock
from time import monotonic

from fastapi import HTTPException
from starlette.responses import JSONResponse

MAX_BODY_BYTES = 64 * 1024
WINDOW = 60
LIMITS = {'create': 36, 'write': 60, 'poll': 180, 'media': 240}


class Admission:
    def __init__(self):
        self.events = defaultdict(deque)
        self.lock = Lock()

    def check(self, category: str, *, units: int = 1) -> None:
        now = monotonic()
        with self.lock:
            q = self.events[category]
            while q and q[0] <= now - WINDOW:
                q.popleft()
            if len(q) + units > LIMITS[category]:
                retry = ceil(q[0] + WINDOW - now) if q else WINDOW
                raise HTTPException(429, 'Shorts request limit reached. Try again shortly.',
                                    headers={'Retry-After': str(max(1, retry)), 'Cache-Control': 'no-store'})
            q.extend([now] * units)


def category(path: str, method: str) -> str:
    if method not in ('GET', 'HEAD', 'OPTIONS'):
        return 'create' if path.rstrip('/') in ('/api/v2/shorts', '/api/v2/shorts/from-news',
                                                '/api/v2/shorts/from-news/batch') else 'write'
    if path.rsplit('/', 1)[-1] in ('video', 'mp4', 'thumbnail', 'export', 'illustration') or '/render-files/' in path:
        return 'media'
    return 'poll'


class ShortsBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        if (scope['type'] != 'http' or scope.get('method') not in ('POST', 'PUT', 'PATCH')
                or not (path == '/api/v2/shorts' or path.startswith('/api/v2/shorts/'))):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get('headers', ()))
        declared = headers.get(b'content-length')
        too_long = bool(declared and (not declared.isdigit() or len(declared) > 8 or int(declared) > MAX_BODY_BYTES))
        body = bytearray()
        while not too_long:
            part = await receive()
            if part['type'] == 'http.disconnect':
                return
            block = part.get('body', b'')
            if len(body) + len(block) > MAX_BODY_BYTES:
                too_long = True
                break
            body.extend(block)
            if not part.get('more_body', False):
                break
        if too_long:
            await JSONResponse({'detail': 'Shorts request body exceeds 64 KiB.'}, status_code=413,
                               headers={'Cache-Control': 'no-store'})(scope, receive, send)
            return
        received = False

        async def replay():
            nonlocal received
            if received:
                return await receive()
            received = True
            return {'type': 'http.request', 'body': bytes(body), 'more_body': False}

        await self.app(scope, replay, send)
