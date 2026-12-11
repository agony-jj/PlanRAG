import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).parent)]
from test_ingestion import document,FakeEmbedder
from planrag.schemas.retrieval import ScreeningQuery,ScreeningPolicy,ScreeningWeights
from planrag.services.metadata_screening import (rank_units_by_metadata,compute_field_similarities,
    compute_metadata_scores,ScreeningError,apply_hard_filters)
from planrag.services.vector_store import initialize_store,embed_and_store_documents


def vector(cosine=1):
    return np.array([cosine,np.sqrt(max(0,1-cosine*cosine))])


def candidate(uid,**fields):
    return dict(unit_id=uid,resource_id='r',generation='gen',signature='sig',field_vectors=fields)


class MathTests(unittest.TestCase):
    def test_cosine_mapping_and_missing_penalty(self):
        q={'knowledge_labels':vector(),'metadata':vector()}
        rows=compute_field_similarities(q,[candidate('a',knowledge_labels=vector(),metadata=vector(-1)),
                                         candidate('b',knowledge_labels=vector())],dimensions=2)
        result=compute_metadata_scores(rows,ScreeningWeights(knowledge_labels=2,metadata=1,knowledge_structure=0))
        self.assertAlmostEqual(result[0].score,2/3)
        self.assertAlmostEqual(result[1].score,2/3)
        self.assertTrue(result[1].field_scores['metadata'].missing)
        self.assertIsNone(result[1].field_scores['metadata'].cosine)
        self.assertEqual(result[0].field_scores['metadata'].cosine,-1)

    def test_absent_query_group_not_in_denominator(self):
        rows=compute_field_similarities({'knowledge_labels':vector()},[candidate('a',knowledge_labels=vector())],dimensions=2)
        result=compute_metadata_scores(rows,ScreeningPolicy().weights)[0]
        self.assertEqual(result.score,1)
        self.assertEqual(set(result.field_scores),{'knowledge_labels'})

    def test_balanced_winner_not_best_in_either_field(self):
        rows=compute_field_similarities({'knowledge_labels':vector(),'metadata':vector()},[
            candidate('specialist-a',knowledge_labels=vector(),metadata=vector(-1)),
            candidate('specialist-b',knowledge_labels=vector(-1),metadata=vector()),
            candidate('balanced',knowledge_labels=vector(.6),metadata=vector(.6))],dimensions=2)
        scores=compute_metadata_scores(rows,ScreeningPolicy().weights)
        self.assertEqual(max(scores,key=lambda r:r.score).unit_id,'balanced')

    def test_invalid_vectors_and_layout_rejected(self):
        for v in ([0,0],[float('nan'),1],[1,2,3]):
            with self.assertRaises(ScreeningError):
                compute_field_similarities({'metadata':v},[],dimensions=2)
        with self.assertRaises(ScreeningError):
            compute_field_similarities({'metadata':vector()},[candidate('a',subject=vector())],dimensions=2)

    def test_policy_validation(self):
        self.assertEqual(ScreeningPolicy().weights.model_dump(),
                         {'knowledge_labels':.5,'knowledge_structure':.3,'metadata':.2})
        for weights in ({'knowledge_labels':-1,'knowledge_structure':1,'metadata':1},
                        {'knowledge_labels':0,'knowledge_structure':0,'metadata':0},
                        {'knowledge_labels':float('nan'),'knowledge_structure':1,'metadata':1}):
            with self.assertRaises(ValueError):ScreeningWeights(**weights)
        with self.assertRaises(ValueError):ScreeningPolicy(metadata_top_k=0)
        with self.assertRaises(ValueError):ScreeningQuery(metadata={'resource_type':'教案'})


class QueryEmbedder(FakeEmbedder):
    def __init__(self):super().__init__();self.queries=[]
    def embed_query_metadata(self,query,policy):
        from planrag.services.ingestion_text import build_metadata_texts,flatten_metadata
        texts=build_metadata_texts(flatten_metadata(query),policy)
        self.queries.append(texts)
        return {f:np.ones(1024,dtype='float32') for f in texts}


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=initialize_store(Path(self.temp.name)/'screen.db');self.addCleanup(self.store.close)
        self.embedder=QueryEmbedder()

    def run_query(self,query,top=50):
        return rank_units_by_metadata(query,self.store,self.embedder,ScreeningPolicy(metadata_top_k=top))

    def test_filter_before_limit_strict_unknown_and_no_writes(self):
        docs=[document(uid=f'u{i:02}') for i in range(5)]
        docs[-1].metadata.grade='五年级'
        embed_and_store_documents(docs,self.store,self.embedder)
        before=self.store.db.total_changes
        result=self.run_query({'knowledge_labels':['蒸发'],'hard_filters':{'grade':'五年级'}},1)
        self.assertEqual([r.unit_id for r in result.units],['u04'])
        self.assertEqual(result.filtered_unit_count,1)
        self.assertEqual(self.store.db.total_changes,before)
        self.assertEqual(len(apply_hard_filters(self.store,{'grade':'五年级'})),1)

    def test_ties_stable_fewer_than_topk_and_all_three_groups(self):
        embed_and_store_documents([document(uid='b'),document(uid='a')],self.store,self.embedder)
        result=self.run_query({'knowledge_labels':['蒸发'],
            'knowledge_structure':{'organization_patterns':['直接陈述'],'description':'直接说明','outline':[]},
            'metadata':{'subject':'科学'}})
        self.assertEqual([r.unit_id for r in result.units],['a','b'])
        self.assertEqual(result.active_groups,['knowledge_labels','knowledge_structure','metadata'])
        self.assertEqual(set(self.embedder.queries[0]),set(result.active_groups))
        for row in result.units:
            self.assertAlmostEqual(row.score,1)
            self.assertTrue(row.signature)

    def test_empty_query_and_only_filters_fail_before_network(self):
        for query in ({},{'hard_filters':{'subject':'科学'}}):
            with self.assertRaises(ScreeningError) as error:self.run_query(query)
            self.assertEqual(error.exception.code,'no_active_scoring_group')
        self.assertFalse(self.embedder.queries)

    def test_no_candidates_skips_embedding(self):
        result=self.run_query({'knowledge_labels':['蒸发']})
        self.assertEqual(result.units,[])
        self.assertFalse(self.embedder.queries)

    def test_profile_mismatch_reported_without_calls(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        self.embedder.profile={**self.embedder.profile,'model':'other'}
        result=self.run_query({'knowledge_labels':['蒸发']})
        self.assertEqual(result.incompatible_unit_count,1)
        self.assertEqual(result.evaluated_unit_count,0)
        self.assertFalse(self.embedder.queries)

    def test_missing_candidate_group_zero_score(self):
        doc=document();doc.metadata.knowledge_labels=[];doc.metadata.knowledge_structure.organization_patterns=[]
        doc.metadata.knowledge_structure.description=None;doc.metadata.knowledge_structure.outline=[]
        embed_and_store_documents([doc],self.store,self.embedder)
        result=self.run_query({'knowledge_labels':['蒸发']})
        self.assertEqual(result.units[0].score,0)
        self.assertTrue(result.units[0].field_scores['knowledge_labels'].missing)

    def test_zero_weight_groups_not_encoded(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        policy=ScreeningPolicy(weights={'knowledge_labels':1,'knowledge_structure':0,'metadata':0})
        result=rank_units_by_metadata({'knowledge_labels':['蒸发'],'metadata':{'subject':'科学'}},self.store,self.embedder,policy)
        self.assertEqual(result.active_groups,['knowledge_labels'])
        self.assertEqual(set(self.embedder.queries[0]),{'knowledge_labels'})

    def test_default_top50_units_not_chunks(self):
        docs=[document('内容。'*600,uid=f'u{i:03}') for i in range(55)]
        embed_and_store_documents(docs,self.store,self.embedder)
        result=self.run_query({'knowledge_labels':['蒸发']})
        self.assertEqual(len(result.units),50)
        self.assertEqual(result.evaluated_unit_count,55)
        self.assertEqual(result.units[-1].unit_id,'u049')
        self.assertEqual(len(self.embedder.queries),1)

    def test_filter_is_parameterized_and_no_relaxation(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        result=self.run_query({'metadata':{'subject':'科学'},'hard_filters':{'subject':"科学' OR 1=1 --"}})
        self.assertEqual(result.units,[])
        self.assertEqual(result.filtered_unit_count,0)
        self.assertFalse(self.embedder.queries)

    def test_cli_returns_json_without_writing_query(self):
        import io,json
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from planrag.screen_cli import main
        embed_and_store_documents([document()],self.store,self.embedder)
        query=Path(self.temp.name)/'query.json'
        query.write_text(json.dumps({'knowledge_labels':['蒸发']}),encoding='utf-8')
        stream=io.StringIO()
        with patch('planrag.screen_cli.EmbeddingClient',return_value=self.embedder),redirect_stdout(stream):
            code=main([str(query),'--db',str(self.store.path)])
        self.assertEqual(code,0)
        self.assertEqual(json.loads(stream.getvalue())['units'][0]['unit_id'],'u')


if __name__=='__main__':unittest.main()
