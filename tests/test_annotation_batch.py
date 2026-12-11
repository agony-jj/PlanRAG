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
from planrag.services.annotation_batch import run_annotation_batch, export_annotation_documents
from planrag.services.annotation_batch import write_json
from planrag.services.annotation_service import AnnotationOptions, AnnotationService
from planrag.services.deepseek_chat import DeepSeekChatClient
from test_annotation_context import build, annotation
from test_deepseek_chat import answer


class AnnotationBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "unit.context.json"
        self.ctx = build()
        self.path.write_text(self.ctx.model_dump_json(), encoding="utf-8")
        self.out = self.root / "batch"
        env = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline"})
        env.start(); self.addCleanup(env.stop)
        self.count = 0

    def service(self, *, fail=False, interrupt=False):
        def handler(_):
            self.count += 1
            if interrupt:
                raise KeyboardInterrupt()
            if fail:
                return httpx.Response(401, json={"error": {"message": "private"}})
            data = annotation(self.ctx).model_dump(); del data["page_content"]
            return httpx.Response(200, json=answer(json.dumps(data)))
        return AnnotationService(DeepSeekChatClient(Settings(deepseek_max_retries=0), transport=httpx.MockTransport(handler)))

    def test_resume_no_key_no_network_and_separate_conversion(self):
        first = run_annotation_batch([self.path], self.out, service=self.service())
        self.assertEqual(first["new_calls"], 1)
        self.assertEqual(first["known_usage"]["total_tokens"], 18)
        with patch.dict(os.environ, {}, clear=True):
            second = run_annotation_batch([self.path], self.out, service=self.service(interrupt=True))
            converted = export_annotation_documents(self.out, self.root / "docs")
        self.assertEqual(second["cache_hits"], 1)
        self.assertEqual(second["new_calls"], 0)
        self.assertEqual(second["known_usage"]["total_tokens"], 0)
        self.assertTrue(converted["successful"])
        doc = json.loads(next((self.root / "docs").glob("*.document.json")).read_text(encoding="utf-8"))
        self.assertEqual(doc["page_content"], self.ctx.page_content)
        self.assertNotIn("evidence", doc["metadata"])
        self.assertEqual(self.count, 1)

    def test_failed_file_does_not_abort_next(self):
        bad = self.root / "bad.context.json"; bad.write_text("not-json")
        result = run_annotation_batch([bad, self.path], self.out, service=self.service())
        self.assertEqual([e["status"] for e in result["units"]], ["failed", "success"])

    def test_failure_rerun_and_retry_failed_retains_successes(self):
        bad = self.root / "bad.context.json"; bad.write_text("not-json")
        run_annotation_batch([self.path, bad], self.out, service=self.service())
        bad.write_text(self.ctx.model_dump_json(), encoding="utf-8")
        result = run_annotation_batch([self.path, bad], self.out, service=self.service(), retry_failed_only=True)
        self.assertTrue(result["successful"])
        self.assertEqual(len(result["units"]), 2)
        self.assertEqual(self.count, 1)  # Identical context also shares the successful cache.

    def test_failed_api_run_is_not_cached_as_success(self):
        run_annotation_batch([self.path], self.out, service=self.service(fail=True))
        result = run_annotation_batch([self.path], self.out, service=self.service())
        self.assertTrue(result["successful"])
        self.assertEqual(result["cache_hits"], 0)
        self.assertEqual(self.count, 2)

    def test_config_change_invalidates_and_force_bypasses(self):
        run_annotation_batch([self.path], self.out, service=self.service())
        service = self.service(); service.client.settings.deepseek_reasoning_effort = "low"
        run_annotation_batch([self.path], self.out, service=service)
        run_annotation_batch([self.path], self.out, service=service, force=True)
        self.assertEqual(self.count, 3)

    def test_corrupt_cache_recomputed(self):
        run_annotation_batch([self.path], self.out, service=self.service())
        next((self.out / "runs").glob("*.json")).write_text("broken")
        result = run_annotation_batch([self.path], self.out, service=self.service())
        self.assertTrue(result["successful"])
        self.assertEqual(self.count, 2)

    def test_interruption_records_running_and_resumes(self):
        with self.assertRaises(KeyboardInterrupt):
            run_annotation_batch([self.path], self.out, service=self.service(interrupt=True))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["units"][0]["status"], "running")
        result = run_annotation_batch([self.path], self.out, service=self.service())
        self.assertTrue(result["successful"])

    def test_conversion_rejects_mismatched_or_failed_run(self):
        run_annotation_batch([self.path], self.out, service=self.service())
        path = next((self.out / "runs").glob("*.json"))
        value = json.loads(path.read_text(encoding="utf-8")); value["run"]["unit_id"] = "other"
        path.write_text(json.dumps(value), encoding="utf-8")
        self.assertFalse(export_annotation_documents(self.out, self.root / "docs")["successful"])

    def test_duplicate_input_does_not_duplicate_calls(self):
        result = run_annotation_batch([self.path, self.path], self.out, service=self.service())
        self.assertEqual(len(result["units"]), 1)
        self.assertEqual(self.count, 1)

    def test_transient_windows_lock_keeps_atomic_write(self):
        original = Path.replace
        attempts = []
        def replace(path, target):
            attempts.append(1)
            if len(attempts) == 1:
                raise PermissionError("transient lock")
            return original(path, target)
        with patch.object(Path, "replace", replace), patch("planrag.services.annotation_batch.time.sleep"):
            write_json(self.root / "atomic.json", {"ok": True})
        self.assertEqual(len(attempts), 2)
        self.assertTrue(json.loads((self.root / "atomic.json").read_text())["ok"])


if __name__ == "__main__":
    unittest.main()
