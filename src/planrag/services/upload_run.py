"""Sequential upload bookkeeping, independent of parsing and paid APIs.

run.json is authoritative; execution.log is a recoverable text projection.
One writer per run. Opening an interrupted run requires its writer to have stopped.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import uuid4

from planrag.schemas.upload import UploadRun, ResourceRecord, STAGES
from planrag.services.annotation_batch import write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_path(path):
    """Only local paths are accepted; never log URLs with credentials/query strings."""
    value = str(path)
    if '://' in value or any(c in value for c in '\r\n\x00'):
        raise ValueError('Expected a local path without control characters')
    return str(Path(value).resolve())


def safe_error(exc):
    if isinstance(exc, UploadStageError):
        return exc.code, UPLOAD_ERRORS[exc.code]
    # Do not serialize str(exc), response bodies, headers or arbitrary exception codes.
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return 'interrupted', '执行被中断；核验已有产物后重跑。'
    if isinstance(exc, TimeoutError):
        return 'timeout', '请求或操作超时；检查服务连接后重跑。'
    if isinstance(exc, PermissionError):
        return 'permission_denied', '文件或数据库访问失败；检查权限和文件占用。'
    if isinstance(exc, FileNotFoundError):
        return 'file_not_found', '所需文件不存在；检查输入和产物路径。'
    if isinstance(exc, ValueError):
        return 'validation_failed', '输入或产物校验失败；检查本阶段输入。'
    return 'stage_failed', '阶段执行失败；检查本阶段输入和服务状态。'


UPLOAD_ERRORS = {
    'parse_incomplete': '解析不完整；查看 parsed/manifest.json 和解析问题列表。',
    'context_incomplete': '上下文组装不完整；查看 contexts/manifest.json。',
    'annotation_incomplete': '标注未全部成功；查看 annotations/manifest.json 中的单元错误码。',
    'document_incomplete': 'Document 导出不完整；查看 documents/manifest.json。',
    'snapshot_mismatch': '单元集合或正文不一致，已阻止不完整快照入库。',
    'source_changed': '处理期间源文件发生变化；重新运行以确保资料一致。',
    'missing_key': '缺少 API Key；请在终端设置 DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY。',
}


class UploadStageError(ValueError):
    def __init__(self, code):
        if code not in UPLOAD_ERRORS:
            raise ValueError('Unknown upload error')
        self.code = code
        super().__init__(code)


class UploadRecordingError(OSError):
    """State/log could not be saved; continuing would lose trustworthy history."""


class UploadRecorder:
    def __init__(self, directory, run):
        self.directory = Path(directory)
        self.run = run

    @classmethod
    def create(cls, output_root, sources, database_path, *, discovery=None):
        paths = list(dict.fromkeys(safe_path(p) for p in sources))
        if not paths and discovery is None:
            raise ValueError('At least one input is required')
        run = UploadRun(run_id=uuid4().hex, database_path=safe_path(database_path),
                        created_at=now(), discovery=discovery or [], resources=[ResourceRecord(input_id=f'input-{i:04d}', source=p)
                                                    for i, p in enumerate(paths, 1)])
        directory = Path(output_root) / run.run_id
        directory.mkdir(parents=True, exist_ok=False)
        obj = cls(directory, run)
        obj._event('run_created')
        for index, entry in enumerate(run.discovery):
            obj._event('discovery', stage='discovery',
                       detail=f'entry={index} outcome={entry.outcome} reason={entry.reason}')
        obj._save()
        return obj

    def _event(self, event, input_id='-', stage='-', detail=''):
        self.run.events.append(f'{now()} run={self.run.run_id} input={input_id} stage={stage} {event} {detail}'.rstrip())
        if getattr(self, 'progress', None):
            self.progress(dict(run_id=self.run.run_id, input_id=input_id, stage=stage, event=event))

    def _save(self):
        resources = self.run.resources
        self.run.summary = {s: sum(r.status == s for r in resources)
                            for s in ('pending', 'running', 'success', 'failed', 'skipped')}
        self.run.summary['cache_hits'] = sum(s.cache_hit for r in resources for s in r.stages)
        self.run.summary['ingested_resources'] = sum(r.stages[-1].status == 'success' for r in resources)
        self.run.summary['duplicates'] = sum(d.outcome == 'duplicate' for d in self.run.discovery)
        self.run.summary['ignored_inputs'] = sum(d.outcome == 'ignored' for d in self.run.discovery)
        self.run.summary['discovery_errors'] = sum(d.outcome == 'failed' for d in self.run.discovery)
        try:
            write_json(self.directory / 'run.json', self.run.model_dump(mode='json'))
            self._write_log()
        except OSError:
            raise UploadRecordingError('Upload state/log write failed') from None

    def _write_log(self):
        temporary = self.directory / 'execution.log.tmp'
        temporary.write_text('\n'.join(self.run.events) + '\n', encoding='utf-8')
        temporary.replace(self.directory / 'execution.log')

    def _resource(self, input_id):
        return next(r for r in self.run.resources if r.input_id == input_id)

    def set_identity(self, input_id, *, content_sha256, resource_id=None):
        if self.run.status != 'running':
            raise ValueError('Run is closed')
        if not re.fullmatch(r'[a-f0-9]{64}', content_sha256):
            raise ValueError('Invalid content fingerprint')
        if resource_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', resource_id):
            raise ValueError('Invalid resource ID')
        resource = self._resource(input_id)
        resource.content_sha256, resource.resource_id = content_sha256, resource_id
        self._save()

    def start_stage(self, input_id, name):
        if self.run.status != 'running' or name not in STAGES:
            raise ValueError('Closed run or unknown stage')
        resource = self._resource(input_id)
        stage = resource.stages[STAGES.index(name)]
        if stage.status != 'pending' or any(s.status != 'success' for s in resource.stages[:STAGES.index(name)]):
            raise ValueError('Stage must follow successful predecessors')
        if any(s.status == 'running' for r in self.run.resources for s in r.stages):
            raise ValueError('Only sequential execution is supported')
        resource.status = stage.status = 'running'
        stage.started_at = now()
        self._event('started', input_id, name)
        self._save()

    def finish_stage(self, input_id, name, *, cache_hit=False, artifacts=(), error=None):
        resource = self._resource(input_id)
        stage = resource.stages[STAGES.index(name)]
        if self.run.status != 'running' or stage.status != 'running':
            raise ValueError('Stage is not running')
        # Only references within the run directory can be persisted as artifacts.
        refs = []
        for artifact in artifacts:
            path = Path(safe_path(artifact))
            refs.append(path.relative_to(self.directory.resolve()).as_posix())
            if not path.is_file():
                raise ValueError('Artifact must exist')
        stage.artifacts = refs
        stage.finished_at = now()
        stage.duration_seconds = max(0, (datetime.fromisoformat(stage.finished_at) - datetime.fromisoformat(stage.started_at)).total_seconds())
        stage.status = 'failed' if error is not None else 'success'
        stage.cache_hit = bool(cache_hit) if error is None else False
        if error is not None:
            stage.error_code, stage.error_message = safe_error(error)
            resource.status = 'failed'
            for remaining in resource.stages[STAGES.index(name) + 1:]:
                remaining.status = 'skipped'
                remaining.error_code = 'upstream_failed'
                self._event('skipped', input_id, remaining.name, 'upstream_failed')
        elif name == STAGES[-1]:
            resource.status = 'success'
        self._event(stage.status, input_id, name,
                    f'seconds={stage.duration_seconds:.3f} cache_hit={stage.cache_hit} '
                    f'{stage.error_code or ""} {stage.error_message or ""}')
        self._save()

    @contextmanager
    def stage(self, input_id, name):
        """Caller may fill cache_hit/artifacts in the yielded result dictionary."""
        self.start_stage(input_id, name)
        result = {}
        try:
            yield result
            self.finish_stage(input_id, name, **result)
        except BaseException as exc:
            if self._resource(input_id).stages[STAGES.index(name)].status == 'running':
                self.finish_stage(input_id, name, error=exc)
            raise

    def finalize(self):
        if self.run.status != 'running':
            raise ValueError('Run is already closed')
        if any(r.status in ('pending', 'running') for r in self.run.resources):
            raise ValueError('Unfinished resources remain')
        successes = sum(r.status == 'success' for r in self.run.resources)
        errors = any(d.outcome == 'failed' for d in self.run.discovery)
        self.run.status = ('success' if successes and successes == len(self.run.resources) and not errors
                           else ('partial' if successes else 'failed'))
        self.run.finished_at = now()
        self._event('run_finished', detail=self.run.status)
        self._save()
        return self.run

    @classmethod
    def recover_interrupted(cls, directory):
        """Explicit offline recovery only, NOT task resumption or ingestion retry."""
        directory = Path(directory)
        run = UploadRun.model_validate_json((directory / 'run.json').read_text(encoding='utf-8'))
        obj = cls(directory, run)
        if run.status == 'running':
            for resource in run.resources:
                active = next((s for s in resource.stages if s.status == 'running'), None)
                if active:
                    obj.finish_stage(resource.input_id, active.name, error=KeyboardInterrupt())
                elif resource.status == 'running':
                    # Interruption between two completed stages; retain those successes.
                    resource.status = 'failed'
                elif resource.status == 'pending':
                    resource.status = 'skipped'
                for stage in resource.stages:
                    if stage.status == 'pending':
                        stage.status = 'skipped'
                        stage.error_code = 'run_interrupted'
            obj._event('recovered_interruption', detail='核验入库状态后再决定是否重跑。')
            obj.finalize()
        else:
            obj._write_log()
        return obj
