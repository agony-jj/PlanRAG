import json
import os
import unittest
from unittest.mock import patch
import httpx
from planrag.config import Settings
from planrag.services.deepseek_chat import DeepSeekChatClient
from planrag.services.lesson_request import parse_lesson_request
from test_deepseek_chat import answer

TEXT = '数学 三年级 除法估算 1课时 40分钟'


def extraction(text=TEXT):
    values = dict(topic='除法估算', subject='数学', grade='三年级', lesson_count=1, duration_minutes=40)
    return dict(request=dict(user_input=text, **values), evidence=[dict(field=k, quote=str(v), origin='explicit')
        for k, v in values.items()], conflicts=[])


class RequestTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-key'}); env.start(); self.addCleanup(env.stop)

    def client(self, responses):
        self.requests = []
        def handler(req):
            self.requests.append(json.loads(req.content))
            value = responses[min(len(self.requests)-1, len(responses)-1)]
            return httpx.Response(200, json=answer(value if isinstance(value, str) else json.dumps(value)))
        return DeepSeekChatClient(Settings(deepseek_max_retries=0), transport=httpx.MockTransport(handler))

    def test_ready_thinking_and_no_reasoning_serialized(self):
        result = parse_lesson_request(TEXT, client=self.client([extraction()]))
        self.assertEqual(result.status, 'ready')
        self.assertEqual(self.requests[0]['thinking'], {'type': 'enabled'})
        self.assertEqual(self.requests[0]['reasoning_effort'], 'high')
        self.assertNotIn('模拟思考', result.model_dump_json())
        self.assertNotIn('offline-key', result.model_dump_json())

    def test_repair_and_bounded_failure(self):
        result = parse_lesson_request(TEXT, client=self.client(['broken', extraction()]))
        self.assertEqual(result.status, 'ready'); self.assertEqual(len(result.calls), 2)
        result = parse_lesson_request(TEXT, client=self.client(['broken']))
        self.assertEqual(result.error_code, 'invalid_extraction'); self.assertEqual(len(result.calls), 2)

    def test_missing_and_explicit_defaults(self):
        value = dict(request=dict(user_input='写教案'), evidence=[], conflicts=[])
        result = parse_lesson_request('写教案', client=self.client([value]), accept_defaults=True)
        self.assertEqual(result.status, 'needs_input')
        self.assertEqual(result.request.duration_minutes, 40)
        self.assertEqual(result.missing_fields, ['topic', 'subject', 'grade'])
        self.assertEqual(len(result.defaults_applied), 2)

    def test_inference_requires_confirmation(self):
        value = extraction(); value['evidence'][1]['origin'] = 'inferred'
        result = parse_lesson_request(TEXT, client=self.client([value]))
        self.assertEqual(result.status, 'needs_input')

    def test_conflict_blocks_ready(self):
        text = TEXT + ' 改成2课时但仍为1课时'
        value = extraction(text)
        value['conflicts'] = [dict(field='lesson_count', quotes=['2课时', '1课时'], question='需要几课时？')]
        result = parse_lesson_request(text, client=self.client([value]), accept_defaults=True)
        self.assertEqual(result.status, 'needs_input')
        self.assertEqual(result.defaults_applied, [])

    def test_fabricated_evidence_rejected(self):
        value = extraction(); value['evidence'][0]['quote'] = '并不存在的原话'
        result = parse_lesson_request(TEXT, client=self.client([value]))
        self.assertEqual(result.error_code, 'invalid_extraction')

    def test_empty_no_network_and_missing_key(self):
        client = self.client([extraction()])
        self.assertEqual(parse_lesson_request('', client=client).error_code, 'invalid_input')
        self.assertEqual(self.requests, [])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(parse_lesson_request(TEXT, client=client).error_code, 'missing_key')

    def test_independent_calls_no_history_leak(self):
        client = self.client([extraction()])
        parse_lesson_request(TEXT, client=client); parse_lesson_request(TEXT, client=client)
        self.assertEqual([len(r['messages']) for r in self.requests], [2, 2])


if __name__ == '__main__': unittest.main()
