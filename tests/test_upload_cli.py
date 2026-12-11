from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from docx import Document

from planrag.upload_cli import main
from test_upload_pipeline import OfflineAnnotation, OfflineEmbedding


class UploadCLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / 'lesson.docx'
        doc = Document(); doc.add_paragraph('课堂教学正文'); doc.save(self.source)
        self.db = self.root / 'kb.db'
        self.out = self.root / 'runs'
        self.options = dict(annotation_service=OfflineAnnotation(), embedder=OfflineEmbedding(), cache_namespace='cli-test')

    def call(self, args):
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(StringIO()):
            code = main(args, service_options=self.options)
        return code, json.loads(stream.getvalue())

    def args(self):
        return ['upload', str(self.source), '--db', str(self.db), '--output-root', str(self.out), '--native-only']

    def test_default_paths_upload(self):
        with patch('planrag.upload_cli.DEFAULT_DATABASE', self.db), patch('planrag.upload_cli.DEFAULT_UPLOADS', self.out):
            code, result = self.call(['upload', str(self.source), '--native-only'])
        self.assertEqual(code, 0)
        self.assertTrue(self.db.is_file())
        self.assertEqual(Path(result['run_directory']).parent, self.out)

    def test_unified_module_help_subprocess(self):
        result = subprocess.run([sys.executable, '-m', 'planrag', 'upload', '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn('--resume', result.stdout)

    def test_single_upload_summary_and_repeat_cache(self):
        code, result = self.call(self.args())
        self.assertEqual(code, 0)
        self.assertEqual(result['summary']['ingested_resources'], 1)
        self.assertTrue(Path(result['log']).is_file())
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        self.options['embedder'] = OfflineEmbedding(fail=True)
        code, repeat = self.call(self.args())
        self.assertEqual(code, 0)
        self.assertNotEqual(result['run_id'], repeat['run_id'])

    def test_partial_failure_and_resume_through_cli(self):
        self.options['embedder'] = OfflineEmbedding(fail=True)
        code, result = self.call(self.args())
        self.assertEqual(code, 2)
        self.assertEqual(result['failures'][0]['stage'], 'ingestion')
        self.options['embedder'] = OfflineEmbedding()
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        code, resumed = self.call(['upload', '--resume', result['run_directory'], '--native-only'])
        self.assertEqual(code, 0)
        self.assertEqual(resumed['status'], 'success')

    def test_directory_recursion_and_partial_exit(self):
        folder = self.root / 'materials'; folder.mkdir()
        self.source.rename(folder / 'lesson.docx')
        (folder / 'bad.docx').write_text('invalid')
        code, result = self.call(['upload', str(folder), '--db', str(self.db), '--output-root', str(self.out), '--recursive', '--native-only'])
        self.assertEqual(code, 2)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['summary']['success'], 1)

    def test_no_cache_and_safe_errors(self):
        self.call(self.args())
        self.options['annotation_service'] = OfflineAnnotation()
        code, _ = self.call(self.args() + ['--no-cache'])
        self.assertEqual(code, 0)
        self.assertGreater(self.options['annotation_service'].calls, 0)
        with patch('planrag.upload_cli.upload_many', side_effect=RuntimeError('sk-private')):
            code, result = self.call(self.args())
        self.assertEqual(code, 1)
        self.assertNotIn('sk-private', json.dumps(result))

    def test_interruption_exit_and_argument_conflicts(self):
        self.options['annotation_service'] = OfflineAnnotation(interrupt=True)
        code, _ = self.call(self.args())
        self.assertEqual(code, 130)
        for args in (['upload'], ['upload', '--resume', 'run', '--db', 'db'], ['upload', '--resume', 'run', 'file']):
            with self.assertRaises(SystemExit) as error:
                with patch('sys.stderr', StringIO()): main(args)
            self.assertEqual(error.exception.code, 2)

    def test_four_formats_from_cli_to_database(self):
        from PIL import Image
        from pptx import Presentation
        import pymupdf
        from test_pdf_parser import FakeOCR
        from test_pptx_parser import FakeRenderer
        from planrag.services.vector_store import initialize_store
        folder = self.root / 'materials'; folder.mkdir()
        self.source.rename(folder / 'lesson.docx')
        pdf = pymupdf.open(); pdf.new_page().insert_text((72, 72), 'Lesson content')
        pdf.save(folder / 'lesson.pdf'); pdf.close()
        deck = Presentation(); slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = '课堂内容'; slide.placeholders[1].text = '教学过程'
        deck.save(folder / 'lesson.pptx')
        Image.new('RGB', (400, 200), 'white').save(folder / 'lesson.png')
        self.options['ocr_client'] = FakeOCR(text='Lesson content')
        with patch('planrag.services.slide_renderer.LibreOfficeRenderer.render', new=FakeRenderer().render):
            code, result = self.call(['upload', str(folder), '--db', str(self.db), '--output-root', str(self.out)])
        self.assertEqual(code, 0)
        self.assertEqual(result['summary']['ingested_resources'], 4)
        with initialize_store(self.db) as store:
            self.assertEqual(len({r['resource_id'] for r in store._active_units()}), 4)


if __name__ == '__main__': unittest.main()
