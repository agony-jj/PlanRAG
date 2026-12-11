import json
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr, ExitStack
from io import StringIO
import unittest
from docx import Document
import test_lesson_retrieval as fixtures
from test_lesson_contracts import sample
from planrag.__main__ import main
from planrag.services.lesson_export import export_lesson_docx
from planrag.services.lesson_generation import LessonGenerationResult
from planrag.services.lesson_request import RequestParseResult
from planrag.schemas.lesson import LessonPlan


class LessonSystemTests(unittest.TestCase):
    setUp = fixtures.LessonRetrievalTests.setUp

    def invoke(self, *, parsed=None, generation=None, filters=None, export_error=False):
        out = self.root/'out'
        args = ['generate', '--text', 'test', '--db', str(self.db), '--output-dir', str(out)]
        if filters:
            file = self.root/'filters.json'; file.write_text(json.dumps(filters), encoding='utf-8')
            args += ['--hard-filters', str(file)]
        with ExitStack() as stack:
            stack.enter_context(patch('planrag.generate_cli.parse_lesson_request', return_value=parsed or RequestParseResult(status='ready', request=fixtures.request())))
            stack.enter_context(patch('planrag.generate_cli.EmbeddingClient', return_value=self.embedder))
            gen = stack.enter_context(patch('planrag.generate_cli.generate_lesson', return_value=generation or LessonGenerationResult(status='success', stage='validation', lesson=LessonPlan.model_validate(sample()))))
            if export_error: stack.enter_context(patch('planrag.generate_cli.export_lesson_docx', side_effect=OSError('private')))
            stack.enter_context(redirect_stdout(StringIO())); stack.enter_context(redirect_stderr(StringIO()))
            code = main(args)
        return code, out, gen

    def test_full_pipeline_readonly_and_log(self):
        before = self.db.read_bytes()
        code, out, gen = self.invoke()
        self.assertEqual(code, 0); self.assertEqual(self.db.read_bytes(), before)
        self.assertTrue((out/'lesson.docx').exists()); gen.assert_called_once()
        events = [json.loads(x) for x in (out/'execution.log').read_text().splitlines()]
        self.assertEqual([e['stage'] for e in events if e['event']=='success'],
                         ['request','retrieval','context','generation','validation','export'])

    def test_needs_input_stops(self):
        code, out, gen = self.invoke(parsed=RequestParseResult(status='needs_input', request=fixtures.request(), questions=['年级？']))
        self.assertEqual(code, 2); gen.assert_not_called()
        self.assertFalse((out/'retrieval.json').exists())

    def test_no_results_stops(self):
        code, out, gen = self.invoke(filters={'subject':'不存在'})
        self.assertEqual(code, 2); gen.assert_not_called()
        self.assertFalse((out/'lesson.docx').exists())

    def test_validation_failure_no_export(self):
        code, out, _ = self.invoke(generation=LessonGenerationResult(stage='validation', error_code='invalid_lesson_output'))
        self.assertEqual(code, 1); self.assertFalse((out/'lesson.docx').exists())
        self.assertEqual(json.loads((out/'run.json').read_text())['stage'], 'validation')

    def test_export_failure_keeps_json(self):
        code, out, _ = self.invoke(export_error=True)
        self.assertEqual(code, 1); self.assertTrue((out/'lesson.json').exists())
        self.assertEqual(json.loads((out/'run.json').read_text())['stage'], 'export')

    def test_docx_sections_text_tables_and_overwrite(self):
        out = self.root/'test.docx'; plan = sample()
        export_lesson_docx(plan, {'sources':{}}, out)
        doc = Document(out)
        text = '\n'.join(p.text for p in doc.paragraphs) + '\n'.join(c.text for t in doc.tables for r in t.rows for c in r.cells)
        for value in [plan['title'], plan['board_plan'], plan['exercises'][0]['question'], plan['exercises'][0]['answer']]:
            self.assertIn(value, text)
        self.assertTrue(doc.tables[0].rows[0]._tr.xpath('./w:trPr/w:tblHeader'))
        with self.assertRaises(ValueError): export_lesson_docx(plan, {'sources':{}}, out)

    def test_invalid_plan_never_creates_docx(self):
        out = self.root/'invalid.docx'; plan = sample()
        plan['periods'][0]['activities'][0]['duration_minutes'] = 2
        with self.assertRaises(ValueError): export_lesson_docx(plan, {'sources':{}}, out)
        self.assertFalse(out.exists())

    def test_routing_keeps_upload(self):
        with patch('planrag.upload_cli.main', return_value=0) as upload:
            self.assertEqual(main(['upload','--help']),0)
            upload.assert_called_once_with(['upload','--help'])

    def test_default_paths_generation(self):
        out = self.root/'automatic'
        with patch('planrag.generate_cli.DEFAULT_DATABASE', self.db), \
             patch('planrag.generate_cli.DEFAULT_UPLOADS', self.root/'runs'), \
             patch('planrag.generate_cli.new_lesson_directory', return_value=out), \
             patch('planrag.generate_cli.parse_lesson_request', return_value=RequestParseResult(status='needs_input', questions=['补充年级'])), \
             redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main(['generate', '--text', '写教案']), 2)
        record = json.loads((out/'run.json').read_text(encoding='utf-8'))
        self.assertEqual(record['output_dir'], str(out))
        self.assertEqual(record['database_path'], str(self.db))


if __name__ == '__main__': unittest.main()
