import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import httpx
from planrag.config import Settings
from planrag.services.deepseek_chat import DeepSeekChatClient
from planrag.services.lesson_context import LessonGenerationContext
from planrag.services.lesson_generation import generate_lesson, parse_lesson_output
from planrag.lesson_generate_cli import main
from test_deepseek_chat import answer
from test_lesson_contracts import sample
from test_lesson_retrieval import request


def context():
    return LessonGenerationContext(request=request(), materials=[dict(source_id='R1', page_content='除法估算方法')],
        source_map={'sources': {'R1': [dict(resource_id='r', unit_id='u', chunk_id='c', location_status='id_only')]}})


class LessonGenerationTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-secret'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.sent = []

    def client(self, content=None, status=200, finish='stop'):
        def handler(req):
            self.sent.append(json.loads(req.content))
            return httpx.Response(status, json=answer(content if content is not None else json.dumps(sample()), finish=finish))
        return DeepSeekChatClient(Settings(deepseek_max_retries=0), transport=httpx.MockTransport(handler))

    def test_success_wire_and_no_secrets_or_reasoning(self):
        result = generate_lesson(context(), client=self.client())
        self.assertEqual(result.status, 'success')
        self.assertTrue(result.content_review_required)
        sent = self.sent[0]
        self.assertEqual(sent['thinking'], {'type': 'enabled'})
        self.assertEqual(sent['reasoning_effort'], 'high')
        self.assertEqual(sent['response_format'], {'type': 'json_object'})
        self.assertEqual(len(sent['messages']), 2)
        self.assertNotIn('模拟思考', result.model_dump_json())
        self.assertNotIn('offline-test-secret', result.model_dump_json())

    def test_invalid_output_no_repair_or_lesson(self):
        for text in ['{}', '```json\n{}\n```', '{"x":1,"x":2}', '{"x":NaN}', '[]']:
            with self.subTest(text=text):
                client = self.client(text)
                result = generate_lesson(context(), client=client)
                self.assertEqual(result.error_code, 'invalid_lesson_output')
                self.assertEqual(result.stage, 'validation')
                self.assertIsNone(result.lesson)
                self.assertEqual(len(client.calls), 1)

    def test_contract_failure_codes(self):
        for kind, expected in [('time', 'period_duration_mismatch'), ('source', 'unknown_source'),
                               ('request', 'request_mismatch: grade')]:
            value = sample()
            if kind == 'time': value['periods'][0]['activities'][0]['duration_minutes'] = 39
            if kind == 'source': value['key_points'][0]['source_ids'] = ['R999']
            if kind == 'request': value['basic_info']['grade'] = '其他年级'
            result = generate_lesson(context(), client=self.client(json.dumps(value)))
            self.assertEqual(result.status, 'failed')
            self.assertIn(expected, result.validation_codes)

    def test_extra_fields_have_safe_nested_locations(self):
        value = sample()
        value['exercises'][0]['private-extra-key'] = 'private-extra-value'
        result = generate_lesson(context(), client=self.client(json.dumps(value)))
        self.assertEqual(result.status, 'failed')
        self.assertIn('extra_forbidden', result.validation_codes)
        self.assertEqual(result.validation_errors, [dict(code='extra_forbidden',
            path=['exercises', 0, '<unknown_field>'])])
        self.assertNotIn('private-extra', result.model_dump_json())
        self.assertIsNone(result.lesson)
        self.assertEqual(len(result.calls), 1)

    def test_api_and_truncation_failures(self):
        for status, finish, code in [(401, 'stop', 'authentication'), (200, 'length', 'truncated')]:
            result = generate_lesson(context(), client=self.client(status=status, finish=finish))
            self.assertEqual(result.error_code, code)
            self.assertEqual(result.stage, 'generation')
            self.assertIsNone(result.lesson)

    def test_missing_key_and_bad_context_do_not_call(self):
        with patch.dict(os.environ, {}, clear=True):
            result = generate_lesson(context(), client=self.client())
            self.assertEqual(result.error_code, 'missing_api_key')
        result = generate_lesson(context(), client=self.client(), max_input_chars=1)
        self.assertEqual(result.stage, 'context')
        self.assertEqual(self.sent, [])

    def test_calls_are_isolated_and_citations_valid(self):
        value = sample(); value['key_points'][0]['source_ids'] = ['R1']
        client = self.client(json.dumps(value))
        for _ in range(2):
            result = generate_lesson(context(), client=client)
            self.assertEqual(result.status, 'success')
            self.assertEqual(len(result.calls), 1)
        self.assertTrue(all(len(s['messages']) == 2 for s in self.sent))

    def test_cli_success_failure_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            for name in ['request', 'retrieval']:
                (root/f'{name}.json').write_text('{}')
            for success in [True, False]:
                out = root/str(success)
                args = ['--request', str(root/'request.json'), '--retrieval', str(root/'retrieval.json'), '--output-dir', str(out)]
                with patch('planrag.lesson_generate_cli.build_lesson_context', return_value=context()), \
                     patch('planrag.services.lesson_generation.DeepSeekChatClient', return_value=self.client(None if success else '{}')), redirect_stdout(StringIO()):
                    self.assertEqual(main(args), 0 if success else 1)
                    original = (out/'result.json').read_bytes()
                    self.assertEqual(main(args), 1)
                    self.assertEqual((out/'result.json').read_bytes(), original)
                self.assertEqual((out/'lesson.json').exists(), success)
                self.assertTrue((out/'sources.json').exists())
                record = json.loads((out/'result.json').read_text(encoding='utf-8'))
                self.assertEqual(record['status'], 'success' if success else 'failed')


if __name__ == '__main__': unittest.main()
