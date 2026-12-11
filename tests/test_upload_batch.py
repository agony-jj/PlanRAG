import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from docx import Document
from PIL import Image
from pptx import Presentation
import pymupdf

from planrag.services.upload_batch import discover_upload_inputs, upload_many
from planrag.services.vector_store import initialize_store
from test_upload_pipeline import OfflineAnnotation, OfflineEmbedding
from test_pdf_parser import FakeOCR
from test_pptx_parser import FakeRenderer


class BatchUploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.inputs = self.root / 'inputs'
        self.inputs.mkdir()
        self.db = self.root / 'kb.db'
        self.output = self.root / 'runs'

    def doc(self, name, text='教学内容。'):
        path = self.inputs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = Document()
        doc.add_heading('课时', 1)
        doc.add_paragraph(text)
        doc.save(path)
        return path

    def upload(self, inputs=None, **kwargs):
        options = dict(database_path=self.db, output_root=self.output, native_only=True,
                       annotation_service=OfflineAnnotation(), embedder=OfflineEmbedding())
        options.update(kwargs)
        return upload_many(inputs if inputs is not None else [self.inputs], **options)

    def test_discovery_sorted_deduplicated_and_case_insensitive_suffix(self):
        a, b = self.doc('a.DOCX'), self.doc('b.docx')
        (self.inputs / 'note.txt').write_text('ignore')
        sources, records = discover_upload_inputs([b, self.inputs, a])
        reverse, _ = discover_upload_inputs([a, self.inputs, b])
        self.assertEqual(sources, [a, b])
        self.assertEqual(sources, reverse)
        self.assertEqual(sum(r.outcome == 'duplicate' for r in records), 2)
        self.assertTrue(any(r.reason == 'unsupported' for r in records))

    def test_recursive_is_opt_in_and_outputs_excluded(self):
        a = self.doc('a.docx')
        b = self.doc('nested/b.docx')
        generated = self.doc('generated/stale.docx')
        sources, _ = discover_upload_inputs(self.inputs)
        self.assertEqual(sources, [a])
        sources, _ = discover_upload_inputs(self.inputs, recursive=True, exclude=[generated.parent])
        self.assertEqual(sources, [a, b])

    def test_same_name_isolated_artifacts_and_distinct_resources(self):
        a, b = self.doc('one/教学资料.docx', '第一份'), self.doc('two/教学资料.docx', '第二份')
        run = self.upload([b, a])
        self.assertEqual(run.status, 'success')
        self.assertEqual(run.summary['ingested_resources'], 2)
        self.assertEqual(len({r.resource_id for r in run.resources}), 2)
        for r in run.resources:
            path = self.output / run.run_id / r.input_id / 'ingestion.json'
            self.assertTrue(path.is_file())
            self.assertTrue(all(ref.startswith(r.input_id + '/') for s in r.stages for ref in s.artifacts))

    def test_bad_explicit_files_do_not_block_good_files(self):
        good = self.doc('z.docx')
        bad = self.inputs / 'b.txt'
        bad.write_text('unsupported')
        corrupt = self.inputs / 'c.docx'
        corrupt.write_text('not a zip')
        missing = self.inputs / 'a.docx'
        run = self.upload([missing, bad, corrupt, good])
        self.assertEqual(run.status, 'partial')
        self.assertEqual(run.summary['failed'], 3)
        self.assertEqual(run.summary['success'], 1)
        self.assertEqual(run.resources[-1].status, 'success')
        self.assertEqual([next(s.name for s in r.stages if s.status == 'failed')
                          for r in run.resources[:-1]], ['preflight', 'preflight', 'parse'])

    def test_annotation_failure_continues_and_preserves_previous_success(self):
        self.doc('a.docx', '第一份')
        self.doc('b.docx', 'FAIL')
        self.doc('c.docx', '第三份')
        service = OfflineAnnotation()
        real = service.run
        def annotate(context):
            service.fail = 'FAIL' in context.page_content
            return real(context)
        service.run = annotate
        run = self.upload(annotation_service=service)
        self.assertEqual([r.status for r in run.resources], ['success', 'failed', 'success'])
        with initialize_store(self.db) as store:
            self.assertEqual(len(store._active_units()), 2)

    def test_embedding_failure_does_not_block_next_resource(self):
        self.doc('a.docx', 'FAIL')
        self.doc('b.docx', '正常内容')
        embedder = OfflineEmbedding()
        real = embedder.embed_texts
        def encode(texts, purpose='document'):
            if any('FAIL' in t for t in texts):
                raise TimeoutError('secret-credential')
            return real(texts, purpose)
        embedder.embed_texts = encode
        run = self.upload(embedder=embedder)
        self.assertEqual(run.status, 'partial')
        self.assertEqual(run.resources[1].status, 'success')
        log = (self.output / run.run_id / 'execution.log').read_text(encoding='utf-8')
        self.assertNotIn('secret-credential', log)
        self.assertIn('input-0001 stage=ingestion', log)

    def test_empty_or_unsupported_directory_is_not_success(self):
        run = self.upload()
        self.assertEqual(run.status, 'failed')
        self.assertEqual(run.resources, [])
        self.assertTrue((self.output / run.run_id / 'run.json').is_file())
        (self.inputs / 'note.txt').write_text('ignore')
        run = self.upload()
        self.assertEqual(run.status, 'failed')
        self.assertEqual(run.summary['ignored_inputs'], 1)

    def test_directory_scan_error_reported_and_other_input_processed(self):
        good = self.doc('good.docx')
        denied = self.inputs / 'denied'
        denied.mkdir()
        import os
        original = os.scandir
        def scan(path):
            if Path(path) == denied:
                raise PermissionError('private')
            return original(path)
        with patch('planrag.services.upload_batch.os.scandir', side_effect=scan):
            run = self.upload([denied, good])
        self.assertEqual(run.status, 'partial')
        self.assertEqual(run.summary['discovery_errors'], 1)
        self.assertEqual(run.summary['success'], 1)
        log = (self.output / run.run_id / 'execution.log').read_text(encoding='utf-8')
        self.assertIn('reason=scan_failed', log)
        self.assertNotIn('private', log)

    def test_user_interrupt_stops_remaining_resources(self):
        self.doc('a.docx')
        self.doc('b.docx')
        with self.assertRaises(KeyboardInterrupt):
            self.upload(annotation_service=OfflineAnnotation(interrupt=True))
        path = next(self.output.glob('*/run.json'))
        run = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(run['status'], 'failed')
        self.assertEqual(run['resources'][1]['status'], 'skipped')
        self.assertFalse(self.db.exists())

    def test_bookkeeping_failure_propagates_stops_batch(self):
        self.doc('a.docx')
        self.doc('b.docx')
        with patch('planrag.services.upload_batch._execute_resource', side_effect=OSError('disk')) as execute:
            with self.assertRaises(OSError): self.upload()
        self.assertEqual(execute.call_count, 1)

    def test_logging_failure_while_recording_failed_resource_is_not_swallowed(self):
        self.doc('a.docx')
        self.doc('b.docx')
        from planrag.services.upload_run import UploadRecordingError
        from planrag.services.annotation_batch import write_json
        def save(path, value):
            if Path(path).name == 'run.json' and value['resources'][0]['status'] == 'failed':
                raise OSError('disk full')
            return write_json(path, value)
        with patch('planrag.services.upload_run.write_json', side_effect=save):
            with self.assertRaises(UploadRecordingError):
                self.upload(annotation_service=OfflineAnnotation(fail=True))
        run = json.loads(next(self.output.glob('*/run.json')).read_text(encoding='utf-8'))
        self.assertEqual(run['resources'][1]['status'], 'pending')

    def test_batch_input_validation_and_database_exclusion(self):
        with self.assertRaises(ValueError): self.upload([])
        with self.assertRaises(ValueError): self.upload(['https://private/key'])
        good = self.doc('a.docx')
        run = self.upload([good, good, self.db])
        self.assertEqual(len(run.resources), 1)
        self.assertEqual(run.status, 'success')
        self.assertEqual(run.summary['duplicates'], 1)

    def test_interruption_preserves_prior_commit_and_marks_partial(self):
        self.doc('a.docx', '先成功')
        self.doc('b.docx', 'STOP')
        self.doc('c.docx', '后续不运行')
        service = OfflineAnnotation()
        real = service.run
        def annotate(context):
            if 'STOP' in context.page_content:
                raise KeyboardInterrupt()
            return real(context)
        service.run = annotate
        with self.assertRaises(KeyboardInterrupt):
            self.upload(annotation_service=service)
        run = json.loads(next(self.output.glob('*/run.json')).read_text(encoding='utf-8'))
        self.assertEqual(run['status'], 'partial')
        self.assertEqual([r['status'] for r in run['resources']], ['success', 'failed', 'skipped'])
        with initialize_store(self.db) as store:
            self.assertEqual(len(store._active_units()), 1)

    def test_four_formats_with_injected_ocr_and_renderer(self):
        self.doc('教学资料.docx')
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), 'Division estimation lesson')
        pdf.save(self.inputs / '教学资料.pdf')
        pdf.close()
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = '估算'
        slide.placeholders[1].text = '教学正文'
        deck.save(self.inputs / '教学资料.pptx')
        Image.new('RGB', (400, 200), 'white').save(self.inputs / '教学资料.png')
        with patch('planrag.services.slide_renderer.LibreOfficeRenderer.render', new=FakeRenderer().render):
            run = self.upload(native_only=False, ocr_client=FakeOCR(text='Division lesson'))
        self.assertEqual(run.status, 'success', run.model_dump_json())
        self.assertEqual(run.summary['ingested_resources'], 4)


if __name__ == '__main__':
    unittest.main()
