"""Launch a disposable exact Shorts router to exercise the real Trending approval path.

The render queue boundary is observed rather than executed. No provider call is allowed.
"""
import base64
import json
from pathlib import Path
import sys
import tempfile

import pytest
from fastapi.testclient import TestClient
from app.config import Settings
from app.context import build_app
from app.main import create_app
from app.schemas.models import GenerationRequest, LayoutType, Scene, ScenePlan, Script
from tests.conftest import auth_env
from tests.test_integrate import TOKEN


def run(data, mode):
    with pytest.MonkeyPatch.context() as mp:
        auth_env.__wrapped__(mp)
        ctx = build_app(Settings(data_dir=data, shorts_api_token=TOKEN))
        req = GenerationRequest(topic='Local test', source_text='Synthetic news fixture only.')
        pipe = ctx.pipeline
        pid = pipe.create(req, owner='integration')
        pipe.save_script(pid, Script(title='Local test', hook='Fixture narration.', sections=[]))
        pipe.save_plan(pid, ScenePlan(duration=4, scenes=[Scene(id='s01', index=0, start=0, end=4,
                        narration='Fixture narration.', layout=LayoutType.title)]))
        ctx.db.update_project(pid, status='ready')
        result = {'pid': pid}
        if mode == 'versioned-output':
            from app.services.integration_outputs import publish
            directory = pipe.pdir(pid)
            versions = []
            for index in (1,2):
                temp = directory / 'synthetic-part.mp4'
                temp.write_bytes(f'Synthetic media {index}, no renderer was run.'.encode())
                temp.replace(directory/'final.mp4')
                v = ctx.db.create_job(pid, 'render', {})
                ctx.db.update_job(v, status='done', stage='done', progress=1)
                publish(directory, v)
                versions.append(v)
            result['versions'] = versions
            ctx.db.update_project(pid, status='done')
        def stop_provider(*_, **__):
            raise AssertionError('approval fixture cannot render or generate')
        for target in ('render', 'prepare', 'voice', 'media'):
            mp.setattr(pipe, target, stop_provider)
        queued = []
        mp.setattr(ctx.jobs, 'submit', lambda _pid, kind, params: queued.append([_pid, kind, params]))
        with TestClient(create_app(ctx)) as client:
            print(json.dumps(result), flush=True)
            for line in sys.stdin:
                item = json.loads(line)
                resp = client.request(item['method'], item['path'], headers=item['headers'], content=item['content'])
                if mode == 'versioned-output':
                    encoded = base64.b64encode(resp.content).decode('ascii')
                    print(json.dumps({'status': resp.status_code, 'headers': dict(resp.headers), 'encoded': encoded}), flush=True)
                else:
                    print(json.dumps({'status': resp.status_code, 'data': resp.json(), 'queued': queued}), flush=True)
        ctx.jobs.pool.shutdown(wait=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='shorts-approval-peer-') as root:
        run(str(Path(root)), sys.argv[1] if len(sys.argv) == 2 else 'approval')
