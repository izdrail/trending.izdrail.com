"""The managed peer's public DTOs. Unknown fields are never passed to the browser."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Revision = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Version = Annotated[str, Field(pattern=r'^[0-9a-f]{12}$')]
ProjectID = Annotated[str, Field(pattern=r'^[a-z0-9][a-z0-9-]{0,63}$')]
SceneID = Annotated[str, Field(pattern=r'^[A-Za-z0-9_-]{1,32}$')]
Label = Annotated[str, Field(max_length=160)]
Text = Annotated[str, Field(max_length=20000)]
Timestamp = Annotated[float, Field(ge=0, le=4102444800)]
JobStatus = Literal['queued', 'running', 'done', 'failed', 'cancelled']
JobKind = Literal['prepare', 'render', 'full', 'chat_action']
JobStage = Literal['queued', 'waiting_dispatch', 'recovering', 'starting', 'retrying', 'script', 'plan', 'voice',
                   'captions', 'media', 'compose', 'check', 'qa', 'render', 'finalize', 'done', 'needs_review',
                   'cancelled', 'failed']
SAFE_JOB_ERRORS = {
    'Edit the narration to use the source date or neutral wording before rendering.',
    'Review the current news illustrations before rendering.',
    'The image worker could not run the required model. Retry the same job when capacity is available.',
    'Illustrations are paused because the configured image worker could not take the request. Your script is saved. Retry this project when capacity is available.',
}
FILES = ('final.mp4', 'thumbnail.jpg', 'export.zip', 'captions.srt', 'metadata.json', 'report.md')


class Wire(BaseModel):
    model_config = ConfigDict(strict=True, extra='ignore', allow_inf_nan=False)


class Hold(Wire):
    code: Literal['image_capacity_visual']
    scene_id: SceneID


class Job(Wire):
    id: Version
    kind: JobKind
    status: JobStatus
    stage: JobStage
    progress: Annotated[float, Field(ge=0, le=1)]
    attempts: Annotated[int, Field(ge=0)]
    error: Text | None
    hold: Hold | None = None


class Stage(Wire):
    name: Label
    state: Literal['pending', 'running', 'done', 'failed']


class Script(Wire):
    title: Annotated[str, Field(max_length=500)]
    description: Text
    narration: list[Text] = Field(max_length=200)


class Scene(Wire):
    id: SceneID
    index: Annotated[int, Field(ge=0)]
    narration: Text
    headline: Text
    layout: Label | None = None
    start: Annotated[float, Field(ge=0)] | None = None
    end: Annotated[float, Field(ge=0)] | None = None
    image_sha256: Revision | None = None
    transition: Label
    can_regenerate: bool


class Keywords(Wire):
    keywords: list[Label] = Field(max_length=12)
    provenance: Literal['saved_at_generation']
    creator: Literal['hyper-sd15-8step-cfg'] | None


class Illustration(Wire):
    asset_sha256: Revision | None
    targets: list[Label] = Field(max_length=30)
    lettering_hint: Label
    decision: Literal['pending', 'approved', 'subject_mismatch', 'suspect_lettering']
    image_prompt: Keywords | None = None


class Controls(Wire):
    voice_key: Label
    voice_speed: float
    music: bool
    music_volume: float
    captions: bool
    transitions: list[Label] = Field(max_length=100)
    video_style: Label | None = None
    image_style: Label | None = None
    video_styles: dict[Label, Label] | None = None
    image_styles: dict[Label, Label] | None = None


class Approval(Wire):
    required: bool
    eligible: bool
    approved_revision: Revision | None


class PeerState(Wire):
    id: ProjectID
    title: Annotated[str, Field(max_length=500)]
    status: Literal['created', 'queued', 'running', 'ready', 'done', 'failed', 'cancelled']
    created_at: Timestamp
    updated_at: Timestamp
    stages: list[Stage] = Field(max_length=30)
    draft_revision: Revision | None
    draft_approval: Approval | None = None
    output_version: Version | None
    output_completed_at: Timestamp | None = None
    protocol_version: Literal[3]
    project_controls_version: Literal[1] | None = None
    editorial_review_required: bool
    illustration_reviews: dict[SceneID, Illustration]
    job: Job | None
    script: Script | None
    controls: Controls
    scenes: list[Scene] = Field(max_length=200)
    outputs: dict[Label, bool]

    @model_validator(mode='after')
    def coherent(self):
        scenes = {scene.id for scene in self.scenes}
        if len(scenes) != len(self.scenes) or not set(self.illustration_reviews) <= scenes:
            raise ValueError('invalid scene relationships')
        if self.output_version and (not self.job or not self.outputs.get('final.mp4')
                                    or self.job.id != self.output_version
                                    or self.job.kind not in ('full', 'render') or self.job.status != 'done'):
            raise ValueError('invalid render version relationships')
        if not self.output_version and (self.outputs.get('final.mp4') or self.status == 'done' and self.job
                                        and self.job.status == 'done' and self.job.kind in ('render', 'full')):
            raise ValueError('missing render version')
        if self.draft_approval and (self.draft_approval.required != self.editorial_review_required or
                                    self.draft_approval.approved_revision not in (None, self.draft_revision) or
                                    (self.draft_approval.eligible and not self.draft_revision)):
            raise ValueError('inconsistent editorial approval')
        return self

    def project_response(self) -> dict:
        data = self.model_dump(exclude_unset=True)
        data['outputs'] = {key: self.outputs[key] for key in FILES if key in self.outputs}
        if self.job and self.job.error and self.job.error not in SAFE_JOB_ERRORS:
            data['job']['error'] = 'Generation failed; review the draft and retry.'
        return data


class ChatMessage(Wire):
    id: Annotated[int, Field(ge=1)]
    role: Literal['user', 'assistant']
    kind: Label
    text: Text


class PeerChat(Wire):
    messages: list[ChatMessage] = Field(max_length=60)
    older_messages: bool
    queued: Annotated[int, Field(ge=0)]
    running: Annotated[int, Field(ge=0)]


class HistoryEntry(Wire):
    id: Version
    kind: JobKind
    status: JobStatus
    stage: Label
    attempts: Annotated[int, Field(ge=0)]
    created_at: Timestamp
    output_version: Version | None

    @model_validator(mode='after')
    def coherent(self):
        if self.output_version and (self.output_version != self.id or self.kind not in ('render', 'full')
                                    or self.status != 'done'):
            raise ValueError('invalid history version')
        return self


class History(Wire):
    history: list[HistoryEntry] = Field(max_length=25)


class Voices(Wire):
    voices: dict[Literal['piper', 'kokoro'], list[Label]]


class Acknowledgement(Wire):
    ok: bool


class DraftAccepted(Wire):
    accepted: Literal[True]


class RenderAccepted(Wire):
    ok: Literal[True]
    job: Literal['render']
