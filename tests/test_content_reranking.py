import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).parent)]
from test_ingestion import document
from test_metadata_screening import QueryEmbedder
from planrag.schemas.retrieval import ScreeningPolicy,DenseRerankPolicy
from planrag.services.metadata_screening import rank_units_by_metadata
from planrag.services.vector_store import initialize_store,embed_and_store_documents
from planrag.services.content_reranking import (rerank_chunks_by_content,rerank_screened_units,
    screen_and_rerank,load_screened_chunks,RerankError)


class ContentEmbedder(QueryEmbedder):
    def __init__(self):super().__init__();self.body_queries=[]
    def embed_query(self,text):
        self.body_queries.append(text)
        return np.ones(1024,dtype='float32')


def chunk(cid,vector,screening_score=0):
    return dict(chunk_id=cid,unit_id='u',resource_id='r',chunk_index=0,start_char=0,end_char=2,
        page_content='正文',vector=vector,generation='g',signature='s',
        metadata=document('正文').metadata.model_dump(),screening_score=screening_score)


class CosineTests(unittest.TestCase):
    def test_raw_cosines_and_no_screening_score_fusion(self):
        candidates=[chunk('opposite',[-1,0],1),chunk('orthogonal',[0,1],1),chunk('same',[2,0],0)]
        ranked=rerank_chunks_by_content([3,0],candidates)
        self.assertEqual([c.chunk_id for c in ranked],['same','orthogonal','opposite'])
        self.assertEqual([c.score for c in ranked],[1,0,-1])
        self.assertEqual(ranked[0].screening_score,0)
        self.assertNotIn('vector',ranked[0].model_dump())

    def test_same_score_stable_ids_and_top_limit(self):
        candidates=[chunk(f'c{i:02}',[1,0]) for i in reversed(range(25))]
        ranked=rerank_chunks_by_content([1,0],candidates)
        self.assertEqual(len(ranked),20)
        self.assertEqual([c.chunk_id for c in ranked],[f'c{i:02}' for i in range(20)])
        self.assertEqual([c.chunk_id for c in ranked],
                         [c.chunk_id for c in rerank_chunks_by_content([1,0],list(reversed(candidates)))])

    def test_bad_vectors_and_duplicates_fail(self):
        for vector in ([0,0],[float('nan'),1],[float('inf'),1],[1,2,3]):
            with self.assertRaises(RerankError):rerank_chunks_by_content([1,0],[chunk('bad',vector)])
        with self.assertRaises(RerankError):rerank_chunks_by_content([0,0],[])
        with self.assertRaises(RerankError):rerank_chunks_by_content([1,0],[chunk('x',[1,0])]*2)

    def test_empty_fewer_candidates_and_policy_validation(self):
        self.assertEqual(rerank_chunks_by_content([1,0],[]),[])
        self.assertEqual(len(rerank_chunks_by_content([1,0],[chunk('x',[1,0])])),1)
        for top in (0,-1,True,1.5):
            with self.assertRaises(ValueError):DenseRerankPolicy(dense_top_k=top)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=initialize_store(Path(self.temp.name)/'dense.db');self.addCleanup(self.store.close)
        self.embedder=ContentEmbedder()

    def ingest(self,docs):return embed_and_store_documents(docs,self.store,self.embedder)

    def screen(self,top=50):
        return rank_units_by_metadata({'knowledge_labels':['蒸发']},self.store,self.embedder,
                                      ScreeningPolicy(metadata_top_k=top))

    def test_expand_all_candidate_chunks_query_once_no_writes(self):
        self.ingest([document('文本。'*600,uid='a'),document('文本。'*600,uid='b'),document(uid='z')])
        screening=self.screen(top=2)
        expected=self.store.load_candidate_chunks(['a','b'])
        before=self.store.db.total_changes
        old_input_count=len(self.embedder.inputs)
        result=rerank_screened_units('蒸发现象的讲解',screening,self.store,self.embedder)
        self.assertEqual(result.candidate_chunk_count,len(expected))
        self.assertGreater(result.candidate_chunk_count,2)
        self.assertEqual({c.unit_id for c in result.chunks},{'a','b'})
        self.assertEqual(self.embedder.body_queries,['蒸发现象的讲解'])
        self.assertEqual(len(self.embedder.inputs),old_input_count)
        self.assertEqual(self.store.db.total_changes,before)
        for c in result.chunks:
            self.assertEqual(c.page_content,self.store.get_unit(c.unit_id).page_content[c.start_char:c.end_char])
        self.assertNotIn('vector',result.model_dump_json())

    def test_default_top20_from_more_than50_chunks(self):
        self.ingest([document('文本。'*900,uid=f'u{i:02}') for i in range(20)])
        result=rerank_screened_units('讲解',self.screen(),self.store,self.embedder)
        self.assertGreater(result.candidate_chunk_count,50)
        self.assertEqual(len(result.chunks),20)

    def test_resource_replaced_fails_before_network(self):
        self.ingest([document()]);screening=self.screen()
        self.ingest([document('替换后的正文')])
        with self.assertRaises(RerankError) as error:
            rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertEqual(error.exception.code,'stale_screening_result')
        self.assertFalse(self.embedder.body_queries)

    def test_deleted_resource_fails_before_network(self):
        self.ingest([document()]);screening=self.screen();self.store.delete_resource('r')
        with self.assertRaises(RerankError):rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertFalse(self.embedder.body_queries)

    def test_profile_mismatch_fails_before_network(self):
        self.ingest([document()]);screening=self.screen()
        self.embedder.profile={**self.embedder.profile,'model':'other'}
        with self.assertRaises(RerankError) as error:
            rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertEqual(error.exception.code,'embedding_profile_mismatch')
        self.assertFalse(self.embedder.body_queries)

    def test_missing_vector_never_silently_skipped(self):
        self.ingest([document()]);screening=self.screen()
        with self.store.db:self.store.db.execute('DELETE FROM chunk_embeddings')
        with self.assertRaises(RerankError) as error:
            rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertEqual(error.exception.code,'incomplete_candidate_chunks')
        self.assertFalse(self.embedder.body_queries)

    def test_corrupt_vector_fails_before_network(self):
        self.ingest([document()]);screening=self.screen()
        with self.store.db:self.store.db.execute('UPDATE chunk_embeddings SET vector=?',(b'bad',))
        with self.assertRaises(RerankError):rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertFalse(self.embedder.body_queries)

    def test_changed_during_embedding_fails_and_query_not_persisted(self):
        self.ingest([document()]);screening=self.screen()
        def changed(text):
            self.store.delete_resource('r')
            return np.ones(1024)
        with patch.object(self.embedder,'embed_query',side_effect=changed):
            with self.assertRaises(RerankError) as error:
                rerank_screened_units('讲解',screening,self.store,self.embedder)
        self.assertEqual(error.exception.code,'stale_screening_result')

    def test_empty_screening_skips_query_embedding(self):
        result=rerank_screened_units('讲解',self.screen(),self.store,self.embedder)
        self.assertEqual(result.chunks,[])
        self.assertFalse(self.embedder.body_queries)

    def test_duplicate_screened_units_rejected(self):
        self.ingest([document()]);screening=self.screen();screening.units*=2
        with self.assertRaises(RerankError):load_screened_chunks(self.store,screening)

    def test_invalid_semantic_and_query_dimensions(self):
        self.ingest([document()]);screening=self.screen()
        with self.assertRaises(RerankError):rerank_screened_units('  ',screening,self.store,self.embedder)
        with patch.object(self.embedder,'embed_query',return_value=[1,0]):
            with self.assertRaises(RerankError):rerank_screened_units('讲解',screening,self.store,self.embedder)

    def test_chunk_source_mismatch_rejected(self):
        self.ingest([document()]);screening=self.screen()
        row=self.store.db.execute('SELECT chunk_json FROM chunks').fetchone()
        data=json.loads(row[0]);data['page_content']='错'*len(data['page_content'])
        with self.store.db:self.store.db.execute('UPDATE chunks SET chunk_json=?',(json.dumps(data),))
        with self.assertRaises(RerankError) as error:load_screened_chunks(self.store,screening)
        self.assertEqual(error.exception.code,'chunk_source_mismatch')

    def test_combined_cli_and_saved_screening(self):
        from planrag.rerank_cli import main
        self.ingest([document()]);screening=self.screen()
        root=Path(self.temp.name);query=root/'query.json';saved=root/'screen.json'
        query.write_text(json.dumps({'semantic_query':'讲解','screening_query':{'knowledge_labels':['蒸发']}}),encoding='utf-8')
        saved.write_text(screening.model_dump_json(),encoding='utf-8')
        for extra in ([],['--screening-result',str(saved)]):
            stream=io.StringIO()
            with patch('planrag.rerank_cli.EmbeddingClient',return_value=self.embedder),redirect_stdout(stream):
                code=main([str(query),'--db',str(self.store.path),*extra])
            self.assertEqual(code,0)
            self.assertEqual(json.loads(stream.getvalue())['chunks'][0]['unit_id'],'u')


if __name__=='__main__':unittest.main()
