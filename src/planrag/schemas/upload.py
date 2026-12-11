"""Upload execution records. No credentials or model payloads belong here."""
from typing import Literal
from pydantic import Field
from planrag.schemas.parsing import Schema

STAGES = ('preflight', 'parse', 'context', 'annotation', 'document', 'ingestion')
StageName = Literal['preflight', 'parse', 'context', 'annotation', 'document', 'ingestion']
Status = Literal['pending', 'running', 'success', 'failed', 'skipped']


class StageRecord(Schema):
    name: StageName
    status: Status = 'pending'
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = Field(default=None, ge=0)
    cache_hit: bool = False
    artifacts: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class ResourceRecord(Schema):
    input_id: str
    source: str
    content_sha256: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    resource_id: str | None = None
    status: Status = 'pending'
    stages: list[StageRecord] = Field(default_factory=lambda: [StageRecord(name=s) for s in STAGES])


class UploadRun(Schema):
    schema_version: Literal['upload-run-1'] = 'upload-run-1'
    run_id: str
    database_path: str
    created_at: str
    finished_at: str | None = None
    status: Literal['running', 'success', 'partial', 'failed'] = 'running'
    resources: list[ResourceRecord]
    discovery: list['DiscoveryRecord'] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)


class DiscoveryRecord(Schema):
    path: str
    outcome: Literal['selected', 'duplicate', 'ignored', 'failed']
    reason: Literal['file', 'unsupported', 'duplicate', 'excluded', 'link', 'scan_failed', 'empty_directory', 'subdirectory']


UploadRun.model_rebuild()
