from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from docx import Document
from test_upload_pipeline import OfflineAnnotation, OfflineEmbedding
from planrag.services.upload_pipeline import upload_one
from planrag.services.upload_resume import resume_upload
from planrag.services.vector_store import initialize_store


class UploadResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / 'lesson.docx'
        doc = Document(); doc.add_paragraph('教学正文'); doc.save(self.source)
        self.db = self.root / 'kb.db'
        self.options = dict(annotation_service=OfflineAnnotation(), embedder=OfflineEmbedding(),
                            native_only=True, cache_namespace='offline-v1')

    def upload(self):
        return upload_one(self.source, database_path=self.db, output_root=self.root / 'runs', **self.options)

    def generation(self):
        with initialize_store(self.db) as store:
            return store.db.execute('SELECT generation FROM resources').fetchone()[0]

    def test_repeat_validates_and_reuses_without_model_calls_or_generation_change(self):
        self.assertEqual(self.upload().status, 'success')
        generation = self.generation()
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        self.options['embedder'] = OfflineEmbedding(fail=True)
        run = self.upload()
        self.assertEqual(run.status, 'success')
        self.assertEqual(self.options['annotation_service'].calls, 0)
        self.assertEqual(self.generation(), generation)

    def test_failed_embedding_resumes_from_annotation(self):
        self.options['embedder'] = OfflineEmbedding(fail=True)
        run = self.upload()
        self.assertEqual(run.status, 'failed')
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        self.options['embedder'] = OfflineEmbedding()
        resumed = resume_upload(self.root / 'runs' / run.run_id, **self.options)
        self.assertEqual(resumed.status, 'success')
        self.assertNotEqual(resumed.run_id, run.run_id)
        self.assertEqual(self.options['annotation_service'].calls, 0)

    def test_corrupt_cache_recomputed(self):
        self.upload()
        index = json.loads(next((self.root / 'runs' / '.upload-cache').glob('*.json')).read_text())
        snapshot = self.root / 'runs' / '.upload-cache' / index['snapshot']
        next((snapshot / 'parsed').glob('*.json')).write_text('broken')
        service = OfflineAnnotation()
        self.options['annotation_service'] = service
        self.assertEqual(self.upload().status, 'success')
        self.assertGreater(service.calls, 0)

    def test_source_change_invalidates(self):
        self.upload()
        doc = Document(); doc.add_paragraph('更新正文'); doc.save(self.source)
        service = OfflineAnnotation(); self.options['annotation_service'] = service
        self.assertEqual(self.upload().status, 'success')
        self.assertGreater(service.calls, 0)

    def test_force_bypass(self):
        self.upload()
        self.options.update(use_cache=False, annotation_service=OfflineAnnotation())
        self.assertEqual(self.upload().status, 'success')
        self.assertGreater(self.options['annotation_service'].calls, 0)

    def test_cache_excludes_libreoffice_profile_tree(self):
        from planrag.services.upload_cache import publish
        origin = self.root / 'origin'
        render = origin / 'artifacts' / 'pptx' / 'hash' / 'render'
        profile = render / 'lo-old' / 'profile'
        profile.mkdir(parents=True)
        (profile / 'private.json').write_text('{}')
        (render / 'rendered.pdf').write_bytes(b'pdf')
        publish(self.root / 'cache', 'test', origin)
        index = json.loads((self.root / 'cache' / 'test.json').read_text())
        self.assertEqual(list(index['files']), ['artifacts/pptx/hash/render/rendered.pdf'])

    def test_configuration_change_invalidates(self):
        self.upload()
        from planrag.config import Settings
        service = OfflineAnnotation()
        self.options.update(settings=Settings(deepseek_max_tokens=16000), annotation_service=service)
        self.assertEqual(self.upload().status, 'success')
        self.assertGreater(service.calls, 0)

    def test_partial_annotation_resume_only_calls_failed_unit(self):
        doc = Document()
        for text in ('first', 'second'):
            doc.add_heading(text, 1); doc.add_paragraph(text)
        doc.save(self.source)
        service = OfflineAnnotation()
        real = service.run
        def annotate(context):
            service.fail = 'second' in context.page_content
            return real(context)
        service.run = annotate
        self.options['annotation_service'] = service
        run = self.upload()
        self.assertEqual(run.status, 'failed')
        service = OfflineAnnotation(); self.options['annotation_service'] = service
        resumed = resume_upload(self.root / 'runs' / run.run_id, **self.options)
        self.assertEqual(resumed.status, 'success')
        self.assertEqual(service.calls, 1)

    def test_interrupt_checkpoint_can_resume(self):
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        with self.assertRaises(KeyboardInterrupt): self.upload()
        directory = next(p for p in (self.root / 'runs').iterdir() if not p.name.startswith('.'))
        self.options['annotation_service'] = OfflineAnnotation()
        self.assertEqual(resume_upload(directory, **self.options).status, 'success')

    def test_commit_succeeded_log_artifact_failed_reconciles(self):
        from planrag.services.annotation_batch import write_json
        def write(path, value):
            if Path(path).name == 'ingestion.json': raise OSError('disk')
            return write_json(path, value)
        with patch('planrag.services.upload_pipeline.write_json', side_effect=write):
            run = self.upload()
        self.assertEqual(run.status, 'failed')
        generation = self.generation()
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        self.options['embedder'] = OfflineEmbedding(fail=True)
        self.assertEqual(resume_upload(self.root / 'runs' / run.run_id, **self.options).status, 'success')
        self.assertEqual(self.generation(), generation)


if __name__ == '__main__': unittest.main()
