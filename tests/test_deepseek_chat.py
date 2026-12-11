"""DeepSeek foundation tests using mocked HTTP only."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from planrag.config import MissingAPIKeyError, Settings
from planrag.services.deepseek_chat import ChatError, DeepSeekChatClient
from planrag.chat_cli import main, smoke_test


def answer(content="最终答案", finish="stop", usage=True):
    result = {"id": "response-test", "object": "chat.completion", "created": 1,
              "model": "deepseek-flash-test", "choices": [
                  {"index": 0, "finish_reason": finish, "message": {
                      "role": "assistant", "content": content, "reasoning_content": "模拟思考"}}]}
    if usage:
        result["usage"] = {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18,
                           "prompt_cache_hit_tokens": 2, "prompt_cache_miss_tokens": 8,
                           "completion_tokens_details": {"reasoning_tokens": 6}}
    return result


class DeepSeekChatTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline-test-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def client(self, handler, retries=0):
        return DeepSeekChatClient(Settings(deepseek_max_retries=retries),
                                  transport=httpx.MockTransport(handler), sleep=lambda _: None)

    def test_wire_parameters_and_usage_reasoning_separation(self):
        def handler(request):
            data = json.loads(request.content)
            self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
            self.assertEqual(data["thinking"], {"type": "enabled"})
            self.assertEqual(data["reasoning_effort"], "high")
            self.assertEqual(data["model"], "deepseek-flash")
            self.assertEqual(data["response_format"], {"type": "json_object"})
            self.assertNotIn("temperature", data)
            self.assertEqual(request.headers["Authorization"], "Bearer offline-test-secret")
            return httpx.Response(200, json=answer())
        client = self.client(handler)
        result = client.complete([{"role": "user", "content": "输出 JSON"}], json_mode=True)
        self.assertEqual(result.content, "最终答案")
        self.assertEqual(result.reasoning_content, "模拟思考")
        self.assertNotIn("reasoning_content", result.model_dump())
        self.assertNotIn("模拟思考", repr(result))
        self.assertEqual(result.call.usage.reasoning_tokens, 6)
        self.assertEqual(result.call.usage.prompt_cache_hit_tokens, 2)
        self.assertEqual(client.calls[0].status, "success")
        self.assertNotIn("offline-test-secret", client.calls[0].model_dump_json())

    def test_sessions_isolated_history_without_reasoning_and_clear(self):
        bodies = []
        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=answer())
        client = self.client(handler)
        a, b = client.new_session("系统"), client.new_session("系统")
        a.send("单元A"); a.send("继续A"); b.send("单元B")
        self.assertNotEqual(a.session_id, b.session_id)
        self.assertEqual([m["role"] for m in bodies[1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(len(bodies[2]["messages"]), 2)
        self.assertNotIn("reasoning_content", bodies[1]["messages"][2])
        self.assertIsInstance(a.messages, tuple)
        with self.assertRaises(ValidationError):
            a.messages[0].content = "mutated"
        a.clear()
        self.assertEqual(len(a.messages), 1)

    def test_missing_key_is_lazy_and_no_network(self):
        with patch.dict(os.environ, {}, clear=True):
            client = self.client(lambda _: self.fail("No HTTP allowed"))
            session = client.new_session()
            with self.assertRaises(MissingAPIKeyError):
                session.send("hello")
            self.assertEqual(session.messages, ())

    def test_rate_limit_retries_only_configured_times(self):
        count = []
        def handler(_):
            count.append(1)
            return httpx.Response(429, json={"error": {"message": "private body"}}) if len(count) == 1 else httpx.Response(200, json=answer())
        client = self.client(handler, retries=1)
        result = client.new_session().send("hello")
        self.assertEqual(len(count), 2)
        self.assertEqual(result.call.attempts, 2)

    def test_authentication_never_retried_and_error_sanitized(self):
        count = []
        def handler(_):
            count.append(1)
            return httpx.Response(401, json={"error": {"message": "offline-test-secret"}})
        client = self.client(handler, retries=3)
        session = client.new_session("system")
        with self.assertRaises(ChatError) as caught:
            session.send("hello")
        self.assertEqual(caught.exception.code, "authentication")
        self.assertNotIn("offline-test-secret", str(caught.exception))
        self.assertEqual(len(count), 1)
        self.assertEqual(len(session.messages), 1)
        self.assertEqual(client.calls[0].error_code, "authentication")

    def test_timeout_retries_bounded_and_failure_keeps_history(self):
        count = []
        def handler(request):
            count.append(1)
            raise httpx.ReadTimeout("private transport error", request=request)
        client = self.client(handler, retries=1)
        session = client.new_session()
        with self.assertRaises(ChatError) as caught:
            session.send("hello")
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(caught.exception.attempts, 2)
        self.assertEqual(len(count), 2)
        self.assertEqual(session.messages, ())

    def test_incomplete_or_empty_output_not_committed_and_usage_kept(self):
        for content, finish, code in [("partial", "length", "truncated"), ("  ", "stop", "empty_content"),
                                      ("denied", "content_filter", "incomplete_response")]:
            with self.subTest(code=code):
                client = self.client(lambda _: httpx.Response(200, json=answer(content, finish)))
                session = client.new_session()
                with self.assertRaises(ChatError) as caught:
                    session.send("hello")
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(client.calls[0].usage.total_tokens, 18)
                self.assertEqual(session.messages, ())

    def test_missing_usage_is_unknown(self):
        client = self.client(lambda _: httpx.Response(200, json=answer(usage=False)))
        self.assertIsNone(client.new_session().send("hello").call.usage.total_tokens)

    def test_invalid_response_is_sanitized_without_retry(self):
        client = self.client(lambda _: httpx.Response(200, json={"private": "offline-test-secret"}))
        with self.assertRaises(ChatError) as caught:
            client.new_session().send("hello")
        self.assertEqual(caught.exception.code, "invalid_response")
        self.assertEqual(client.calls[0].attempts, 1)

    def test_invalid_input_endpoint_effort_rejected_before_network(self):
        client = self.client(lambda _: self.fail("No HTTP allowed"))
        for messages in [[], [{"role": "user", "content": "  "}], [{"role": "assistant", "content": "hello"}]]:
            with self.assertRaises(ValueError):
                client.complete(messages)
        client.settings.deepseek_base_url = "http://api.deepseek.com"
        with self.assertRaises(ValueError):
            client.new_session().send("hello")
        with self.assertRaises(ValidationError):
            Settings(deepseek_reasoning_effort="none")

    def test_online_smoke_logic_with_three_mock_requests(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                result = {"answer": 2}
            else:
                marker = body["messages"][1]["content"].split("测试标识 ")[1].split("。")[0]
                result = {"marker": marker}
            return httpx.Response(200, json=answer(json.dumps(result)))
        summary = smoke_test(self.client(handler))
        self.assertTrue(summary["successful"])
        self.assertEqual(len(requests), 3)
        self.assertEqual(len(requests[-1]["messages"]), 4)

    def test_manual_smoke_writes_only_safe_report_on_failure(self):
        client = self.client(lambda _: httpx.Response(401, json={"error": {"message": "offline-test-secret"}}))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "live.json"
            with patch("planrag.chat_cli.DeepSeekChatClient", return_value=client):
                self.assertEqual(main(["--smoke-test", "--report", str(path)]), 1)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("offline-test-secret", text)
            self.assertNotIn("reasoning_content", text)
            self.assertFalse(json.loads(text)["successful"])

    def test_manual_chat_clear_and_exit(self):
        client = self.client(lambda _: httpx.Response(200, json=answer()))
        with patch("planrag.chat_cli.DeepSeekChatClient", return_value=client), patch(
                "builtins.input", side_effect=["你好", "/clear", "/exit"]):
            self.assertEqual(main([]), 0)
        self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
