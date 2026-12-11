import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from planrag.schemas.upload import STAGES, UploadRun
from planrag.services.upload_run import UploadRecorder


class UploadRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def create(self, count=1):
        return UploadRecorder.create(self.root / 'runs',
                                     [self.root / f'资料{i}.pptx' for i in range(count)], self.root / 'kb.db')

    def complete(self, recorder, uid):
        for name in STAGES:
            with recorder.stage(uid, name):
                pass

    def test_complete_roundtrip_and_summary(self):
        r = self.create()
        r.set_identity('input-0001', content_sha256='a' * 64, resource_id='resource_1')
        self.complete(r, 'input-0001')
        run = r.finalize()
        loaded = UploadRun.model_validate_json((r.directory / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(run, loaded)
        self.assertEqual(run.status, 'success')
        self.assertEqual(run.summary['ingested_resources'], 1)
        self.assertFalse((self.root / 'kb.db').exists())
        self.assertTrue(all(s.duration_seconds >= 0 for s in run.resources[0].stages))

    def test_cache_is_success_and_artifacts_relative(self):
        r = self.create()
        artifact = r.directory / '结果.json'
        artifact.write_text('{}', encoding='utf-8')
        with r.stage('input-0001', 'preflight') as result:
            result.update(cache_hit=True, artifacts=[artifact])
        s = r.run.resources[0].stages[0]
        self.assertEqual(s.status, 'success')
        self.assertEqual(s.artifacts, ['结果.json'])
        self.assertEqual(r.run.summary['cache_hits'], 1)

    def test_failure_isolation_and_redaction(self):
        r = self.create(2)
        secret = 'sk-SECRET authorization bearer private request body'
        with self.assertRaises(TimeoutError):
            with r.stage('input-0001', 'preflight'):
                raise TimeoutError(secret)
        self.complete(r, 'input-0002')
        self.assertEqual(r.finalize().status, 'partial')
        self.assertEqual(r.run.resources[0].stages[1].status, 'skipped')
        for name in ('run.json', 'execution.log'):
            content = (r.directory / name).read_text(encoding='utf-8')
            self.assertNotIn(secret, content)
            self.assertIn('timeout', content)
            self.assertIn('input-0001', content)

    def test_invalid_order_double_start_and_incomplete_finish(self):
        r = self.create(2)
        with self.assertRaises(ValueError): r.start_stage('input-0001', 'parse')
        r.start_stage('input-0001', 'preflight')
        with self.assertRaises(ValueError): r.start_stage('input-0002', 'preflight')
        with self.assertRaises(ValueError): r.start_stage('input-0001', 'preflight')
        with self.assertRaises(ValueError): r.finalize()

    def test_exception_interrupt_preserved_and_reraised(self):
        r = self.create()
        with self.assertRaises(KeyboardInterrupt):
            with r.stage('input-0001', 'preflight'):
                raise KeyboardInterrupt()
        self.assertEqual(r.finalize().status, 'failed')
        self.assertEqual(r.run.resources[0].stages[0].error_code, 'interrupted')

    def test_hard_interrupt_recovery_and_log_rebuild(self):
        r = self.create(2)
        r.start_stage('input-0001', 'preflight')
        (r.directory / 'execution.log').write_text('broken', encoding='utf-8')
        recovered = UploadRecorder.recover_interrupted(r.directory)
        self.assertEqual(recovered.run.status, 'failed')
        self.assertEqual(recovered.run.resources[1].status, 'skipped')
        self.assertNotIn('broken', (r.directory / 'execution.log').read_text(encoding='utf-8'))
        again = UploadRecorder.recover_interrupted(r.directory)
        self.assertEqual(again.run, recovered.run)

    def test_interrupt_between_stages_preserves_success(self):
        r = self.create()
        with r.stage('input-0001', 'preflight'): pass
        recovered = UploadRecorder.recover_interrupted(r.directory)
        self.assertEqual(recovered.run.resources[0].stages[0].status, 'success')
        self.assertEqual(recovered.run.resources[0].stages[1].status, 'skipped')
        self.assertEqual(recovered.run.status, 'failed')

    def test_artifact_escape_blocks_stage_success(self):
        r = self.create()
        outside = self.root / 'outside.json'
        outside.write_text('{}')
        with self.assertRaises(ValueError):
            with r.stage('input-0001', 'preflight') as result:
                result['artifacts'] = [outside]
        self.assertEqual(r.run.resources[0].status, 'failed')

    def test_atomic_state_survives_log_failure(self):
        r = self.create()
        with patch.object(r, '_write_log', side_effect=OSError('disk')):
            with self.assertRaises(OSError): r.start_stage('input-0001', 'preflight')
        data = json.loads((r.directory / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(data['resources'][0]['stages'][0]['status'], 'running')
        recovered = UploadRecorder.recover_interrupted(r.directory)
        self.assertEqual(recovered.run.status, 'failed')

    def test_reject_url_control_char_and_empty_inputs(self):
        for sources in ([], ['https://user:key@host/file'], ['bad\nname']):
            with self.assertRaises(ValueError):
                UploadRecorder.create(self.root, sources, self.root / 'kb.db')

    def test_distinct_runs_and_closed_guard(self):
        a, b = self.create(), self.create()
        self.assertNotEqual(a.directory, b.directory)
        self.complete(a, 'input-0001')
        a.finalize()
        with self.assertRaises(ValueError): a.start_stage('input-0001', 'preflight')
        with self.assertRaises(ValueError): a.finalize()


if __name__ == '__main__':
    unittest.main()
