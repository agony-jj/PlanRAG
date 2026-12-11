"""Full annotation pipeline with mocked DeepSeek HTTP, no external requests."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from planrag.config import Settings
from planrag.schemas.annotation import AnnotationPayload
from planrag.services.annotation_service import AnnotationError, AnnotationOptions, AnnotationService, annotate_unit
from planrag.services.deepseek_chat import DeepSeekChatClient
from test_annotation_context import build, annotation
from test_deepseek_chat import answer
from planrag.annotate_cli import main as annotation_main


class AnnotationServiceTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"})
        env.start(); self.addCleanup(env.stop)
        self.ctx = build()
        self.payload = annotation(self.ctx).model_dump()
        del self.payload["page_content"]
        self.requests = []

    def service(self, outputs, **options):
        responses = iter(outputs)
        def handler(request):
            self.requests.append(json.loads(request.content))
            value = next(responses)
            return value if isinstance(value, httpx.Response) else httpx.Response(200, json=answer(value))
        return AnnotationService(DeepSeekChatClient(Settings(deepseek_max_retries=0),
            transport=httpx.MockTransport(handler)), options=AnnotationOptions(**options))

    def test_valid_result_keeps_evidence_and_returns_no_document(self):
        service = self.service([json.dumps(self.payload)])
        result = service.run(self.ctx)
        self.assertEqual(result.status, "success")
        self.assertIsInstance(result.annotation, AnnotationPayload)
        self.assertEqual(result.annotation.page_content, self.ctx.page_content)
        self.assertTrue(result.annotation.evidence)
        self.assertEqual(result.trace.review_status, "pending")
        self.assertEqual(result.attempts[0].call.usage.total_tokens, 18)
        self.assertNotIn("reasoning_content", result.model_dump_json())
        self.assertEqual(self.requests[0]["thinking"], {"type": "enabled"})
        self.assertEqual(self.requests[0]["response_format"], {"type": "json_object"})

    def test_invalid_json_is_repaired_once(self):
        result = self.service(["not JSON", json.dumps(self.payload)]).run(self.ctx)
        self.assertEqual(result.status, "success")
        self.assertEqual([a.phase for a in result.attempts], ["initial", "repair"])
        self.assertEqual(result.attempts[0].issues[0].code, "invalid_json_object")
        self.assertEqual([m["role"] for m in self.requests[1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(self.requests[1]["messages"][2]["content"], "not JSON")
        self.assertNotIn("reasoning_content", self.requests[1]["messages"][2])

    def test_schema_missing_fields_repaired(self):
        result = self.service(["{}", json.dumps(self.payload)]).run(self.ctx)
        self.assertEqual(result.status, "success")
        self.assertTrue(any(i.code == "missing" for i in result.attempts[0].issues))

    def test_fake_quote_repaired_with_context_error(self):
        bad = json.loads(json.dumps(self.payload)); bad["evidence"][0]["quote"] = "fake"
        result = self.service([json.dumps(bad), json.dumps(self.payload)]).run(self.ctx)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.attempts[0].issues[0].code, "invalid_evidence_source_or_quote")

    def test_two_invalid_outputs_stop_and_exception_exposes_safe_result(self):
        service = self.service(["{}", "{}"])
        with self.assertRaises(AnnotationError) as caught:
            service.annotate_unit(self.ctx)
        run = caught.exception.result
        self.assertEqual(run.error_code, "annotation_validation_failed")
        self.assertIsNone(run.annotation)
        self.assertEqual(len(run.attempts), 2)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(run.trace.review_status, "needs_review")

    def test_no_repair_option_and_duplicate_keys_nan_nonobject_rejected(self):
        for bad in ['{"metadata":{},"metadata":{}}', '{"x":NaN}', '[]', '```json\n{}\n```']:
            with self.subTest(bad=bad):
                run = self.service([bad], max_repairs=0).run(self.ctx)
                self.assertEqual(run.status, "failed")
                self.assertEqual(run.attempts[0].issues[0].code, "invalid_json_object")

    def test_full_content_mode_rejects_rewrite(self):
        payload = {**self.payload, "page_content": "rewritten"}
        run = self.service([json.dumps(payload)], include_page_content=True, max_repairs=0).run(self.ctx)
        self.assertEqual(run.attempts[0].issues[0].code, "content_changed")
        payload["page_content"] = self.ctx.page_content
        self.assertEqual(self.service([json.dumps(payload)], include_page_content=True).run(self.ctx).status, "success")

    def test_auth_failure_not_repaired(self):
        run = self.service([httpx.Response(401, json={"error": {"message": "test-key"}})]).run(self.ctx)
        self.assertEqual(run.error_code, "authentication")
        self.assertEqual(len(run.attempts), 1)
        self.assertNotIn("test-key", run.model_dump_json())

    def test_missing_key_no_request(self):
        service = self.service([])
        with patch.dict(os.environ, {}, clear=True):
            run = service.run(self.ctx)
        self.assertEqual(run.error_code, "missing_api_key")
        self.assertEqual(self.requests, [])

    def test_truncation_no_annotation_repair(self):
        run = self.service([httpx.Response(200, json=answer("partial", finish="length"))]).run(self.ctx)
        self.assertEqual(run.error_code, "truncated")
        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(run.attempts[0].call.usage.total_tokens, 18)

    def test_budget_prevents_request(self):
        run = self.service([], max_prompt_chars=1).run(self.ctx)
        self.assertEqual(run.error_code, "prompt_invalid_or_too_large")
        self.assertEqual(self.requests, [])

    def test_calls_do_not_share_history_and_input_unchanged(self):
        service = self.service([json.dumps(self.payload)] * 2)
        before = self.ctx.model_dump_json()
        service.annotate_unit(self.ctx); service.annotate_unit(self.ctx)
        self.assertEqual(len(self.requests[0]["messages"]), 2)
        self.assertEqual(len(self.requests[1]["messages"]), 2)
        self.assertEqual(before, self.ctx.model_dump_json())

    def test_convenience_function(self):
        service = self.service([json.dumps(self.payload)])
        self.assertIsInstance(annotate_unit(self.ctx, client=service.client), AnnotationPayload)

    def test_error_input_not_echoed_in_repair(self):
        bad = {**self.payload, "Authorization: Bearer secret": "private"}
        run = self.service([json.dumps(bad), json.dumps(self.payload)]).run(self.ctx)
        self.assertEqual(run.status, "success")
        self.assertEqual(run.attempts[0].issues[0].code, "extra_forbidden")
        self.assertEqual(run.attempts[0].issues[0].field, "")
        self.assertNotIn("private", self.requests[1]["messages"][-1]["content"])

    def test_cli_writes_annotation_run_without_document(self):
        service = self.service([json.dumps(self.payload)])
        with tempfile.TemporaryDirectory() as folder:
            path, out = Path(folder) / "context.json", Path(folder) / "run.json"
            path.write_text(self.ctx.model_dump_json(), encoding="utf-8")
            with patch("planrag.annotate_cli.DeepSeekChatClient", return_value=service.client):
                self.assertEqual(annotation_main([str(path), "--output", str(out)]), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "success")
            self.assertIn("evidence", data["annotation"])
            self.assertNotIn("document", data)

    def test_repair_prompt_budget_failure_does_not_send_second_request(self):
        from planrag.services.annotation_prompts import build_annotation_prompt
        limit = build_annotation_prompt(self.ctx).input_chars
        run = self.service(["{}"], max_prompt_chars=limit).run(self.ctx)
        self.assertEqual(run.error_code, "prompt_invalid_or_too_large")
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
