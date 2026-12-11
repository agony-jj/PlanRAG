import io,json,sys,tempfile,unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).parent)]
from test_ingestion import document
from test_content_reranking import ContentEmbedder,chunk
from test_annotation_schema import source
from planrag.schemas.retrieval import SelectionPolicy,SelectedCandidate,MMRTrace
from planrag.services.vector_store import initialize_store,embed_and_store_documents
from planrag.services.content_reranking import screen_and_rerank
from planrag.services.retrieval_selection import (deduplicate_candidates,select_mmr,assemble_results,
    finalize_retrieval,retrieve,load_source_catalog,SelectionError)


def candidate(cid,score,vector,text=None,uid='u',rid='r'):
    c=chunk(cid,vector);c.update(score=score,unit_id=uid,resource_id=rid)
    c['metadata']=document(uid=uid,rid=rid).metadata.model_dump()
    c['page_content']=text or cid;c['end_char']=len(c['page_content'])
    return c


class SelectionMathTests(unittest.TestCase):
    def test_exact_duplicate_hash_id_and_all_sources(self):
        a=candidate('a',.8,[1,0],'相同内容')
        b=candidate('b',.9,[1,0],'相同内容',uid='u2',rid='r2')
        groups=deduplicate_candidates([a,b,a])
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]['chunk_id'],'b')
        self.assertEqual({c.chunk_id for c in groups[0]['members']},{'a','b'})
        self.assertNotIn('members',a)

    def test_no_whitespace_or_semantic_collapse(self):
        groups=deduplicate_candidates([candidate('a',1,[1,0],'正文'),candidate('b',1,[1,0],'正文 '),
                                       candidate('c',1,[1,0],'另一个活动')])
        self.assertEqual(len(groups),3)

    def test_conflicting_duplicate_id_rejected(self):
        with self.assertRaises(SelectionError):
            deduplicate_candidates([candidate('a',1,[1,0],'文本'),candidate('a',1,[1,0],'不同文本')])

    def test_mmr_trades_small_relevance_for_diversity(self):
        candidates=[candidate('A',.9,[.9,np.sqrt(1-.9**2)]),candidate('B',.89,[.89,np.sqrt(1-.89**2)]),
                    candidate('C',.8,[.8,-.6])]
        selected=select_mmr(deduplicate_candidates(candidates),top_k=3,lambda_=.7)
        self.assertEqual([s.representative.chunk_id for s in selected],['A','C','B'])
        self.assertAlmostEqual(selected[0].mmr.mmr_score,.7*.95)
        self.assertAlmostEqual(selected[1].mmr.relevance,.9)
        redundancy=(.8*.9-.6*np.sqrt(.19)+1)/2
        self.assertAlmostEqual(selected[1].mmr.redundancy,redundancy)
        self.assertAlmostEqual(selected[1].mmr.mmr_score,.7*.9-.3*redundancy)

    def test_lambda_endpoints_first_most_relevant_and_ties(self):
        candidates=[candidate('b',.9,[1,0]),candidate('a',1,[1,0]),candidate('c',.8,[-1,0])]
        self.assertEqual([s.representative.chunk_id for s in select_mmr(candidates,lambda_=1)],['a','b','c'])
        self.assertEqual([s.representative.chunk_id for s in select_mmr(candidates,lambda_=0)],['a','c','b'])
        ties=[candidate('b',1,[1,0]),candidate('a',1,[1,0])]
        self.assertEqual(select_mmr(ties)[0].representative.chunk_id,'a')

    def test_empty_fewer_than_k_and_bad_policy_or_vectors(self):
        self.assertEqual(select_mmr([]),[])
        self.assertEqual(len(select_mmr([candidate('a',1,[1,0])])),1)
        for kwargs in ({'final_top_k':0},{'mmr_lambda':1.1},{'mmr_lambda':float('nan')}):
            with self.assertRaises(ValueError):SelectionPolicy(**kwargs)
        for vector in ([0,0],[float('nan'),0]):
            with self.assertRaises(ValueError):select_mmr([candidate('a',1,vector)])


class RetrievalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=initialize_store(Path(self.temp.name)/'retrieval.db');self.addCleanup(self.store.close)
        self.embedder=ContentEmbedder()
        self.query={'semantic_query':'蒸发教学','screening_query':{'knowledge_labels':['蒸发']}}

    def ingest(self,docs):return embed_and_store_documents(docs,self.store,self.embedder)

    def test_complete_pipeline_top5_and_no_extra_embeddings_or_writes(self):
        self.ingest([document(f'第{i}个活动的正文',uid=f'u{i:02}') for i in range(30)])
        before=self.store.db.total_changes;inputs=len(self.embedder.inputs)
        result=retrieve(self.query,self.store,self.embedder)
        self.assertEqual(len(result.reranking.chunks),20)
        self.assertEqual(result.deduplicated_candidate_count,20)
        self.assertEqual(len(result.hits),5)
        self.assertEqual([h.evidence_id for h in result.hits],['R1','R2','R3','R4','R5'])
        self.assertEqual(len(self.embedder.queries),1)
        self.assertEqual(len(self.embedder.body_queries),1)
        self.assertEqual(len(self.embedder.inputs),inputs)
        self.assertEqual(self.store.db.total_changes,before)
        self.assertEqual(result.unresolved_source_count,5)
        self.assertNotIn('"vector"',result.model_dump_json())

    def test_same_text_different_resources_preserve_all_metadata(self):
        docs=[document('相同的教学内容',uid='a',rid='ra'),document('相同的教学内容',uid='b',rid='rb')]
        docs[1].metadata.teaching_role='课堂导入'
        self.ingest(docs)
        result=retrieve(self.query,self.store,self.embedder)
        self.assertEqual(len(result.hits),1)
        self.assertEqual(result.removed_duplicate_count,1)
        self.assertEqual({s.chunk.metadata.teaching_role for s in result.hits[0].sources},{'概念讲解','课堂导入'})
        self.assertEqual(len(result.display_passages),2)

    def test_overlap_display_exact_union_not_used_for_mmr(self):
        doc=document('  '+''.join(str(i%10) for i in range(1800))+'  ')
        self.ingest([doc]);dense=screen_and_rerank(self.query,self.store,self.embedder)
        result=finalize_retrieval(dense,self.store,SelectionPolicy(final_top_k=20))
        self.assertGreater(len(result.hits),1)
        self.assertEqual(len(result.display_passages),1)
        self.assertEqual(result.display_passages[0].page_content,doc.page_content)
        self.assertEqual(len(result.display_passages[0].chunk_ids),len(result.hits))
        separate=finalize_retrieval(dense,self.store,SelectionPolicy(merge_overlapping_passages=False))
        self.assertEqual(len(separate.display_passages),len(separate.hits))

    def test_empty_no_network_and_fewer_than_five(self):
        result=retrieve(self.query,self.store,self.embedder)
        self.assertEqual(result.hits,[]);self.assertEqual(result.display_passages,[])
        self.assertFalse(self.embedder.body_queries)
        self.ingest([document()])
        self.assertEqual(len(retrieve(self.query,self.store,self.embedder).hits),1)

    def test_stale_dense_result_and_outside_chunk_rejected(self):
        self.ingest([document()]);dense=screen_and_rerank(self.query,self.store,self.embedder)
        bad=dense.model_copy(deep=True);bad.chunks[0].chunk_id='not-stored'
        with self.assertRaises(SelectionError):finalize_retrieval(bad,self.store)
        self.store.delete_resource('r')
        with self.assertRaises(ValueError):finalize_retrieval(dense,self.store)

    def test_tampered_dense_content_rejected(self):
        self.ingest([document()]);dense=screen_and_rerank(self.query,self.store,self.embedder)
        dense.chunks[0].screening_score=.1
        with self.assertRaises(SelectionError):finalize_retrieval(dense,self.store)

    def test_truncated_saved_result_rejected(self):
        self.ingest([document()]);dense=screen_and_rerank(self.query,self.store,self.embedder)
        dense.chunks=[]
        with self.assertRaises(SelectionError) as error:finalize_retrieval(dense,self.store)
        self.assertEqual(error.exception.code,'incomplete_reranking_result')

    def test_no_backfill_outside_dense_topk(self):
        from planrag.schemas.retrieval import DenseRerankPolicy
        self.ingest([document('重复文本',uid='a'),document('重复文本',uid='b'),document('不同内容',uid='c')])
        # Equal simulated cosines: use an explicitly recorded two-chunk dense result
        # with the duplicate pair, still drawn from the actual candidate snapshot.
        dense=screen_and_rerank(self.query,self.store,self.embedder,rerank_policy=DenseRerankPolicy(dense_top_k=2))
        from planrag.schemas.retrieval import RankedChunk
        from planrag.services.content_reranking import load_screened_chunks
        pair=[c for c in load_screened_chunks(self.store,dense.screening) if c['unit_id'] in {'a','b'}]
        dense.chunks=[RankedChunk(**{k:c[k] for k in RankedChunk.model_fields if k!='score'},score=1) for c in pair]
        result=finalize_retrieval(dense,self.store)
        self.assertEqual(len(result.hits),1)
        self.assertEqual({s.chunk.unit_id for s in result.hits[0].sources},{'a','b'})

    def test_context_catalog_loader_and_evidence_omission(self):
        from test_annotation_context import build
        ctx=build()
        root=Path(self.temp.name)
        (root/'fixture.context.json').write_text(ctx.model_dump_json(),encoding='utf-8')
        catalog=load_source_catalog(root)
        self.assertEqual(catalog[ctx.unit_id]['page_content'],ctx.page_content)
        self.assertNotIn('evidence_sources',catalog[ctx.unit_id]['provenance'])

    def test_provenance_projection_and_mismatch(self):
        doc=document();self.ingest([doc])
        provenance=source().model_dump(exclude={'evidence_sources'})
        provenance.update(unit_id='u',resource_id='r')
        catalog={'u':{'page_content':doc.page_content,'provenance':provenance}}
        result=retrieve(self.query,self.store,self.embedder,source_catalog=catalog)
        self.assertEqual(result.unresolved_source_count,0)
        self.assertEqual(result.hits[0].sources[0].provenance.source_path,'教学资料.docx')
        self.assertNotIn('evidence_sources',result.model_dump_json())
        catalog['u']['page_content']='错误原文'
        with self.assertRaises(SelectionError):finalize_retrieval(result.reranking,self.store,source_catalog=catalog)

    def test_cli_saved_result_no_key_and_live_entry(self):
        from planrag.retrieve_cli import main
        self.ingest([document()]);dense=screen_and_rerank(self.query,self.store,self.embedder)
        root=Path(self.temp.name);saved=root/'dense.json';query=root/'query.json'
        saved.write_text(dense.model_dump_json(),encoding='utf-8')
        query.write_text(json.dumps(self.query),encoding='utf-8')
        for args in (['--rerank-result',str(saved)],[str(query)]):
            stream=io.StringIO()
            with patch('planrag.retrieve_cli.EmbeddingClient',return_value=self.embedder),redirect_stdout(stream):
                code=main([*args,'--db',str(self.store.path)])
            self.assertEqual(code,0)
            self.assertEqual(len(json.loads(stream.getvalue())['hits']),1)


if __name__=='__main__':unittest.main()
