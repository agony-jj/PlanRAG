import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
from planrag.schemas.lesson import LessonPlanRequest
from planrag.services.lesson_request import RequestParseResult
from planrag.services.lesson_retrieval import build_retrieval_query, retrieve_lesson_materials, load_upload_source_catalog
from planrag.services.vector_store import SQLiteStore, initialize_store, embed_and_store_documents
from planrag.lesson_retrieve_cli import main
from test_ingestion import document
from test_content_reranking import ContentEmbedder
from test_annotation_context import build


def request():
    return LessonPlanRequest(user_input='三年级数学除法估算，一课时40分钟', topic='除法估算', subject='数学', grade='三年级', lesson_count=1, duration_minutes=40)


class LessonRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd()); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.db = self.root/'test.db'
        self.embedder = ContentEmbedder()
        with initialize_store(self.db) as store:
            embed_and_store_documents([document('除法估算教学正文')], store, self.embedder)

    def test_mapping_no_hard_filters_or_default_role(self):
        r = request(); r.teaching_preferences.organization_patterns = ['情境引入']
        r.teaching_preferences.teaching_methods = ['讲解']
        q = build_retrieval_query(r)
        self.assertEqual(q.screening_query.knowledge_labels, ['除法估算'])
        self.assertIsNone(q.screening_query.metadata.teaching_role)
        self.assertIsNone(q.screening_query.hard_filters.grade)
        self.assertEqual(q.screening_query.metadata.teaching_method, '讲解')
        self.assertEqual(q.screening_query.knowledge_structure.organization_patterns, ['情境引入'])

    def test_multiple_methods_preserved_in_body(self):
        r = request(); r.teaching_preferences.teaching_methods = ['讲解', '情境教学']
        q = build_retrieval_query(r)
        self.assertIsNone(q.screening_query.metadata.teaching_method)
        self.assertIn('情境教学', q.semantic_query)

    def test_pending_request_blocks_embedding(self):
        with SQLiteStore(self.db, read_only=True) as store:
            with self.assertRaises(ValueError):
                retrieve_lesson_materials(RequestParseResult(status='needs_input', request=request()), store, self.embedder)
        self.assertEqual(self.embedder.body_queries, [])

    def test_end_to_end_readonly_and_default_weights(self):
        before = self.db.read_bytes()
        with SQLiteStore(self.db, read_only=True) as store:
            result = retrieve_lesson_materials(request(), store, self.embedder)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['retrieval']['reranking']['screening']['policy']['weights'],
                         dict(knowledge_labels=.5, knowledge_structure=.3, metadata=.2))
        self.assertEqual(self.db.read_bytes(), before)

    def test_empty_hard_constraint_no_relaxation(self):
        with SQLiteStore(self.db, read_only=True) as store:
            result = retrieve_lesson_materials(request(), store, self.embedder, hard_filters={'subject':'不存在学科'})
        self.assertEqual(result['status'], 'no_results')
        self.assertEqual(self.embedder.body_queries, [])

    def test_upload_catalog_manifest_scope_and_stale_text(self):
        ctx = build()
        doc = document(ctx.page_content, uid=ctx.unit_id, rid=ctx.resource_id)
        with initialize_store(self.db) as store: embed_and_store_documents([doc], store, self.embedder)
        run = self.root/'runs'/'one'; run.mkdir(parents=True)
        (run/'unit.context.json').write_text(ctx.model_dump_json(),encoding='utf-8')
        (run/'stale.context.json').write_text('invalid')
        manifest = dict(resources=[dict(status='success', stages=[dict(name='context',status='success',artifacts=['unit.context.json'])])])
        (run/'run.json').write_text(json.dumps(manifest))
        with SQLiteStore(self.db, read_only=True) as store:
            catalog = load_upload_source_catalog(self.root/'runs',store)
            self.assertIn(ctx.unit_id,catalog)
            manifest['resources'][0]['stages'][0]['artifacts']=['../../escape.context.json']
            (run/'run.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): load_upload_source_catalog(run,store)

    def test_cli_artifacts_and_empty_output_guard(self):
        path = self.root/'request.json'; path.write_text(request().model_dump_json(),encoding='utf-8')
        args=['--request',str(path),'--db',str(self.db),'--output-dir',str(self.root/'out')]
        with patch('planrag.lesson_retrieve_cli.EmbeddingClient',return_value=self.embedder), redirect_stdout(StringIO()):
            self.assertEqual(main(args),0)
            self.assertEqual(main(args),1)
        self.assertTrue((self.root/'out'/'retrieval.json').exists())


if __name__=='__main__': unittest.main()
