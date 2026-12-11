"""Single-resource upload orchestration. No subprocesses or implicit resume."""
from hashlib import sha256
from pathlib import Path

from planrag.config import Settings, MissingAPIKeyError
from planrag.parsers.base import detect_format
from planrag.parse_cli import run_batch
from planrag.schemas.parsing import ParsedResource
from planrag.services.annotation_batch import run_annotation_batch, export_annotation_documents, write_json
from planrag.services.annotation_service import AnnotationService
from planrag.services.context_export import export_resource_contexts
from planrag.services.deepseek_chat import DeepSeekChatClient
from planrag.services.document_export import load_documents
from planrag.services.embedding import EmbeddingClient
from planrag.services.upload_run import UploadRecorder, UploadStageError, UploadRecordingError
from planrag.services.vector_store import initialize_store, embed_and_store_documents
from planrag.services import upload_cache


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def _execute_resource(recorder, uid, *, work_dir=None, settings=None,
               native_only=False, ocr_client=None, annotation_service=None, embedder=None,
               context_policy=None, chunk_policy=None, metadata_policy=None,
               use_cache=True, cache_namespace=None):
    """Execute one resource in an existing run; ordinary failures are recorded."""
    root = (work_dir or recorder.directory).resolve()
    source = Path(recorder._resource(uid).source)
    parsed_dir, context_dir = root / 'parsed', root / 'contexts'
    annotation_dir, document_dir = root / 'annotations', root / 'documents'
    key = None
    cache_root = recorder.directory.parent / '.upload-cache'
    restored = False
    try:
        with recorder.stage(uid, 'preflight'):
            cfg = (settings or Settings()).model_copy(update={'data_dir': root / 'artifacts'})
            if not source.is_file():
                raise FileNotFoundError()
            detect_format(source)
            fingerprint = file_digest(source)
            # Custom clients opt in with an explicit versioned namespace.
            cache_enabled = use_cache and (cache_namespace is not None or
                (ocr_client is None and annotation_service is None and embedder is None))
            if cache_enabled:
                key = upload_cache.cache_key(source, fingerprint, cfg, native_only, cache_namespace)
                restored = upload_cache.restore(cache_root, key, root)
            # Reject output nesting that could change the source or database target.
            if source == Path(recorder.run.database_path) or Path(recorder.run.database_path).is_dir():
                raise ValueError('Invalid database target')
            try:
                if annotation_service is None and not restored:
                    cfg.require_api_key('deepseek')
                if not restored and (embedder is None or (not native_only and ocr_client is None)):
                    cfg.require_api_key('dashscope')
            except MissingAPIKeyError:
                raise UploadStageError('missing_key') from None
            recorder.set_identity(uid, content_sha256=fingerprint)

        with recorder.stage(uid, 'parse') as outcome:
            import json
            manifest = None
            if restored and (parsed_dir / 'manifest.json').exists():
                candidate = json.loads((parsed_dir / 'manifest.json').read_text(encoding='utf-8'))
                if candidate['resources'][0]['status'] == 'success':
                    manifest = candidate
                    outcome['cache_hit'] = True
            if manifest is None:
                manifest = run_batch([source], parsed_dir, settings=cfg,
                                     native_only=native_only, ocr_client=ocr_client)
            row = manifest['resources'][0]
            if row['status'] != 'success':
                raise UploadStageError('parse_incomplete')
            parsed_path = Path(row['result'])
            parsed = ParsedResource.model_validate_json(parsed_path.read_text(encoding='utf-8'))
            if parsed.resource.sha256 != fingerprint or file_digest(source) != fingerprint:
                raise UploadStageError('source_changed')
            recorder.set_identity(uid, content_sha256=fingerprint, resource_id=parsed.resource.resource_id)
            outcome['artifacts'] = [parsed_dir / 'manifest.json', parsed_path]

        with recorder.stage(uid, 'context') as outcome:
            contexts = export_resource_contexts(parsed, parsed_path, context_dir, policy=context_policy)
            if not contexts['successful']:
                raise UploadStageError('context_incomplete')
            expected_ids = {u.unit_id for u in parsed.units}
            if {e['unit_id'] for e in contexts['units']} != expected_ids:
                raise UploadStageError('snapshot_mismatch')
            paths = [context_dir / (e['stem'] + '.context.json') for e in contexts['units']]
            outcome['artifacts'] = [context_dir / 'manifest.json', *paths]

        with recorder.stage(uid, 'annotation') as outcome:
            service = annotation_service or AnnotationService(DeepSeekChatClient(cfg))
            annotations = run_annotation_batch(paths, annotation_dir, service=service)
            if not annotations['successful']:
                raise UploadStageError('annotation_incomplete')
            if (len(annotations['units']) != len(expected_ids) or
                    {e.get('unit_id') for e in annotations['units']} != expected_ids):
                raise UploadStageError('snapshot_mismatch')
            outcome.update(artifacts=[annotation_dir / 'manifest.json'],
                           cache_hit=annotations['cache_hits'] == len(expected_ids))

        with recorder.stage(uid, 'document') as outcome:
            exported = export_annotation_documents(annotation_dir, document_dir)
            if not exported['successful']:
                raise UploadStageError('document_incomplete')
            docs = load_documents(document_dir)
            if (len(docs) != len(expected_ids) or {d.metadata.unit_id for d in docs} != expected_ids or
                    any(d.metadata.resource_id != parsed.resource.resource_id for d in docs)):
                raise UploadStageError('snapshot_mismatch')
            texts = {u.unit_id: u.content.text for u in parsed.units}
            if any(d.page_content != texts[d.metadata.unit_id] for d in docs):
                raise UploadStageError('snapshot_mismatch')
            outcome['artifacts'] = [document_dir / 'manifest.json',
                                    *[document_dir / e['output'] for e in exported['units']]]

        with recorder.stage(uid, 'ingestion') as outcome:
            if file_digest(source) != fingerprint:
                raise UploadStageError('source_changed')
            with initialize_store(recorder.run.database_path) as store:
                result = embed_and_store_documents(docs, store, embedder or EmbeddingClient(cfg),
                                                   chunk_policy=chunk_policy, metadata_policy=metadata_policy)
            # This artifact is written only AFTER the database transaction committed.
            target = root / 'ingestion.json'
            write_json(target, result)
            outcome.update(artifacts=[target], cache_hit=result['reused_units'] == len(docs))
    except (KeyboardInterrupt, SystemExit):
        raise
    except UploadRecordingError:
        raise
    except Exception:
        # A bookkeeping write failure may leave ambiguous state: do not mask it as
        # an ordinary processing failure or retry a potentially committed ingestion.
        if recorder._resource(uid).status != 'failed':
            raise
    finally:
        if key is not None:
            try:
                upload_cache.publish(cache_root, key, root)
            except OSError:
                raise UploadRecordingError('Upload checkpoint write failed') from None


def upload_one(source, *, database_path, output_root='data/uploads', **options):
    """Single-file service, preserving the stage-two API and artifact layout."""
    recorder = UploadRecorder.create(output_root, [source], database_path)
    try:
        _execute_resource(recorder, 'input-0001', **options)
    except (KeyboardInterrupt, SystemExit):
        recorder.finalize()
        raise
    return recorder.finalize()
