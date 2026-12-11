import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from docx import Document
import numpy as np

from planrag.config import Settings
from planrag.schemas.annotation import AnnotationPayload
from planrag.schemas.context import ContextPolicy
from planrag.services.annotation_service import AnnotationOptions, AnnotationRun
from planrag.services.upload_pipeline import upload_one
from planrag.services.vector_store import initialize_store
from planrag.services.document_export import load_documents


class OfflineAnnotation:
    def __init__(self, fail=False, interrupt=False, callback=None):
        self.client = SimpleNamespace(settings=Settings())
        self.options = AnnotationOptions()
        self.fail, self.interrupt, self.callback = fail, interrupt, callback
        self.calls = 0

    def run(self, context):
        self.calls += 1
        if self.interrupt:
            raise KeyboardInterrupt()
        if self.callback:
            self.callback()
        if self.fail:
            return AnnotationRun(unit_id=context.unit_id, context_fingerprint=context.fingerprint,
                                 error_code='offline_failure')
        payload = AnnotationPayload.model_validate(dict(page_content=context.page_content, knowledge_labels=[],
            knowledge_structure=dict(organization_patterns=[], description=None, outline=[], evidence_ids=[]),
            metadata=dict(subject=None, grade=None, teaching_role=None, teaching_method=None, resource_type=None),
            evidence=[]))
        return AnnotationRun(status='success', unit_id=context.unit_id,
                             context_fingerprint=context.fingerprint, annotation=payload)


class OfflineEmbedding:
    profile = dict(provider='offline', model='fake', dimensions=1024, encoding_version='1')
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0
    def embed_texts(self, texts, purpose='document'):
        self.calls += 1
        if self.fail:
            raise TimeoutError('private-api-key')
        return np.ones((len(texts), 1024), dtype='float32')


class UploadPipelineTests(unittest.TestCase):
    def setUp(self):
        # Keep hashed annotation paths below Windows' legacy path limit.
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / '教学资料.docx'
        self.db = self.root / 'kb.db'
        self.write_source('蒸发是液态水转化为水蒸气的现象。')

    def write_source(self, text):
        doc = Document()
        doc.add_heading('蒸发', 1)
        doc.add_paragraph(text)
        doc.save(self.source)

    def upload(self, **kwargs):
        args = dict(database_path=self.db, output_root=self.root / 'runs', native_only=True,
                    annotation_service=OfflineAnnotation(), embedder=OfflineEmbedding())
        args.update(kwargs)
        return upload_one(self.source, **args)

    def failure_stage(self, run):
        return next(s for s in run.resources[0].stages if s.status == 'failed')

    def snapshot(self):
        with initialize_store(self.db) as store:
            return [tuple(r) for r in store.db.execute('SELECT * FROM units ORDER BY unit_id')]

    def test_real_docx_full_pipeline_and_vector_roundtrip(self):
        embedding = OfflineEmbedding()
        run = self.upload(embedder=embedding)
        self.assertEqual(run.status, 'success')
        root = self.root / 'runs' / run.run_id
        docs = load_documents(root / 'documents')
        with initialize_store(self.db) as store:
            units = store._active_units()
            chunks = store.load_candidate_chunks([d.metadata.unit_id for d in docs], profile=embedding.profile)
        self.assertEqual(len(units), len(docs))
        self.assertGreater(len(chunks), 0)
        self.assertEqual(len(chunks[0]['vector']), 1024)
        self.assertIn('蒸发', chunks[0]['page_content'])
        self.assertTrue((root / 'ingestion.json').is_file())
        self.assertTrue((root / 'execution.log').is_file())
        self.assertEqual(run.summary['ingested_resources'], 1)

    def test_annotation_failure_keeps_previous_snapshot(self):
        self.assertEqual(self.upload().status, 'success')
        old = self.snapshot()
        self.write_source('新增教学内容。')
        run = self.upload(annotation_service=OfflineAnnotation(fail=True))
        self.assertEqual(self.failure_stage(run).error_code, 'annotation_incomplete')
        self.assertEqual(self.snapshot(), old)
        self.assertEqual(run.resources[0].stages[-1].status, 'skipped')

    def test_embedding_failure_rolls_back_and_redacts(self):
        self.upload()
        old = self.snapshot()
        self.write_source('修改后的内容。')
        run = self.upload(embedder=OfflineEmbedding(fail=True))
        self.assertEqual(self.failure_stage(run).name, 'ingestion')
        self.assertEqual(self.snapshot(), old)
        log = (self.root / 'runs' / run.run_id / 'execution.log').read_text(encoding='utf-8')
        self.assertNotIn('private-api-key', log)

    def test_context_failure_prevents_annotation(self):
        service = OfflineAnnotation()
        run = self.upload(annotation_service=service, context_policy=ContextPolicy(max_target_chars=1))
        self.assertEqual(self.failure_stage(run).name, 'context')
        self.assertEqual(service.calls, 0)
        self.assertFalse(self.db.exists())

    def test_parse_partial_is_blocked(self):
        from planrag.parse_cli import run_batch
        def partial(*args, **kwargs):
            result = run_batch(*args, **kwargs)
            result['resources'][0]['status'] = 'partial'
            return result
        with patch('planrag.services.upload_pipeline.run_batch', side_effect=partial):
            run = self.upload()
        self.assertEqual(self.failure_stage(run).error_code, 'parse_incomplete')
        self.assertFalse(self.db.exists())

    def test_document_missing_unit_rejected(self):
        from planrag.services.document_export import load_documents as real_load
        with patch('planrag.services.upload_pipeline.load_documents', side_effect=lambda p: real_load(p)[:-1]):
            run = self.upload()
        self.assertEqual(self.failure_stage(run).error_code, 'snapshot_mismatch')
        self.assertFalse(self.db.exists())

    def test_document_export_failure_is_localized(self):
        with patch('planrag.services.upload_pipeline.export_annotation_documents', return_value={'successful': False}):
            run = self.upload()
        self.assertEqual(self.failure_stage(run).error_code, 'document_incomplete')
        self.assertFalse(self.db.exists())

    def test_source_mutation_prevents_publish(self):
        run = self.upload(annotation_service=OfflineAnnotation(callback=lambda: self.write_source('另一个版本。')))
        self.assertEqual(self.failure_stage(run).error_code, 'source_changed')
        self.assertFalse(self.db.exists())

    def test_repeat_reuses_stored_vectors(self):
        self.upload()
        embedding = OfflineEmbedding()
        run = self.upload(embedder=embedding)
        self.assertEqual(run.status, 'success')
        self.assertEqual(embedding.calls, 0)
        self.assertTrue(run.resources[0].stages[-1].cache_hit)

    def test_database_write_failure_preserves_active_snapshot(self):
        self.upload()
        old = self.snapshot()
        with initialize_store(self.db) as store:
            store.db.execute("CREATE TRIGGER reject_chunk BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT, 'offline'); END")
            store.db.commit()
        self.write_source('需要更新的教学内容。')
        run = self.upload()
        self.assertEqual(self.failure_stage(run).name, 'ingestion')
        self.assertEqual(self.snapshot(), old)

    def test_one_failed_unit_blocks_whole_resource(self):
        doc = Document()
        for title in ('蒸发', '凝结'):
            doc.add_heading(title, 1)
            doc.add_paragraph(title + '教学内容。')
        doc.save(self.source)
        service = OfflineAnnotation()
        real_run = service.run
        def fail_second(context):
            if service.calls == 1:
                service.fail = True
            return real_run(context)
        service.run = fail_second
        run = self.upload(annotation_service=service)
        self.assertEqual(service.calls, 2)
        self.assertEqual(self.failure_stage(run).name, 'annotation')
        self.assertFalse(self.db.exists())

    def test_other_resource_survives_successful_replacement(self):
        self.upload()
        first_id = self.snapshot()[0][2]
        self.source = self.root / '第二份.docx'
        self.write_source('另一份资料。')
        self.upload()
        self.write_source('更新另一份资料。')
        self.assertEqual(self.upload().status, 'success')
        rows = self.snapshot()
        self.assertEqual(len({r[2] for r in rows}), 2)
        self.assertIn(first_id, {r[2] for r in rows})

    def test_missing_key_detected_before_parse(self):
        with patch.dict(os.environ, {}, clear=True):
            run = self.upload(annotation_service=None, embedder=None)
        self.assertEqual(self.failure_stage(run).error_code, 'missing_key')
        self.assertFalse(self.db.exists())

    def test_invalid_file_and_keyboard_interrupt(self):
        self.source.unlink()
        self.assertEqual(self.failure_stage(self.upload()).name, 'preflight')
        self.write_source('内容')
        with self.assertRaises(KeyboardInterrupt):
            self.upload(annotation_service=OfflineAnnotation(interrupt=True))
        records = [json.loads(p.read_text(encoding='utf-8')) for p in (self.root / 'runs').glob('*/run.json')]
        self.assertTrue(any(r['resources'][0]['stages'][3]['error_code'] == 'interrupted' for r in records))
        self.assertFalse(self.db.exists())


if __name__ == '__main__':
    unittest.main()
