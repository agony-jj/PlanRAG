import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from planrag.config import Settings
from planrag.schemas.annotation import TeachingDocument
from planrag.schemas.ingestion import ChunkPolicy, MetadataTextPolicy
from planrag.services.ingestion_text import split_document, flatten_metadata, build_metadata_texts
from planrag.services.embedding import EmbeddingClient, EmbeddingError, validate_embeddings
from planrag.services.vector_store import initialize_store, embed_and_store_documents


def document(text='第一段内容。\n第二段内容。', uid='u', rid='r'):
    return TeachingDocument(page_content=text, metadata=dict(resource_id=rid,unit_id=uid,
        knowledge_labels=['蒸发'], knowledge_structure={'organization_patterns':['直接陈述'], 'description':'直接说明蒸发现象。', 'outline':['蒸发现象']},
        subject='科学', grade=None, resource_type='教案',teaching_role='概念讲解',teaching_method='讲解'))


class FakeEmbedder:
    profile = {'provider':'offline-test', 'model':'fake', 'dimensions':1024, 'encoding_version':'1'}
    def __init__(self):
        self.inputs=[]
    def embed_texts(self, texts, purpose='document'):
        self.inputs.extend(texts)
        return np.ones((len(texts),1024), dtype='float32')


class TextTests(unittest.TestCase):
    def test_short_unit_and_langchain_contract(self):
        doc=document(); original=doc.model_dump_json()
        chunks=split_document(doc.to_document())
        self.assertEqual([c.page_content for c in chunks],[doc.page_content])
        self.assertEqual(original,doc.model_dump_json())
        self.assertEqual(chunks,split_document(doc))

    def test_structure_no_overlap_and_exact_ranges(self):
        doc=document('甲'*7+'\n'+'乙'*7+'\n'+'丙'*7)
        chunks=split_document(doc,ChunkPolicy(max_chars=10,overlap_chars=2))
        self.assertEqual(''.join(c.page_content for c in chunks),doc.page_content)
        self.assertEqual([c.start_char for c in chunks],[0,8,16])
        for c in chunks:
            self.assertEqual(c.page_content,doc.page_content[c.start_char:c.end_char])

    def test_forced_overlap_coverage_and_stable_ids(self):
        doc=document('数'*35)
        policy=ChunkPolicy(max_chars=10,overlap_chars=2)
        chunks=split_document(doc,policy)
        self.assertTrue(all(len(c.page_content)<=10 for c in chunks))
        self.assertEqual(chunks[-1].end_char,35)
        self.assertEqual(chunks[1].start_char,8)
        self.assertNotEqual(chunks[0].chunk_id,split_document(document('算'*35),policy)[0].chunk_id)

    def test_flatten_preserves_paths_types_and_excludes_empty(self):
        flat=flatten_metadata({'a.b':{'x':[0,False,None,'']},'a':{'b':1}})
        self.assertEqual(len(flat),3)
        self.assertIn('$["a.b"]["x"][1]',flat)
        self.assertNotEqual(flat['$["a"]["b"]'],flat['$["a.b"]["x"][0]'])

    def test_fields_and_structure_associations(self):
        meta=document().metadata.model_dump()
        texts=build_metadata_texts(flatten_metadata(meta))
        self.assertNotIn('resource_id',texts)
        self.assertNotIn('grade',texts)
        self.assertIn('organization_patterns',texts['knowledge_structure'])
        self.assertIn('outline',texts['knowledge_structure'])
        self.assertIn('直接说明蒸发现象',texts['knowledge_structure'])
        self.assertEqual(set(texts), {'knowledge_labels','knowledge_structure','metadata'})
        self.assertIn('subject: 科学',texts['metadata'])
        self.assertNotIn('resource_type',str(texts))
        nested={'knowledge_labels':meta['knowledge_labels'],'knowledge_structure':meta['knowledge_structure'],
                'metadata':{k:meta[k] for k in ('subject','grade','teaching_role','teaching_method')}}
        self.assertEqual(build_metadata_texts(flatten_metadata(nested)),texts)
        self.assertNotIn('第一段',str(texts))
        with self.assertRaises(ValueError): MetadataTextPolicy(fields=('unit_id',))


class EmbeddingTests(unittest.TestCase):
    def client(self, handler, **kwargs):
        return EmbeddingClient(Settings(max_retries=0,**kwargs),transport=httpx.MockTransport(handler),sleep=lambda _:None)

    def test_native_batch_order_and_query_purpose(self):
        requests=[]
        def handler(req):
            body=json.loads(req.content); requests.append(body)
            values=body['input']['texts']
            return httpx.Response(200,json={'output':{'embeddings':[
                {'text_index':i,'embedding':[float(i+1)]*1024} for i in reversed(range(len(values)))]}})
        client=self.client(handler)
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'offline'}):
            out=client.embed_texts(['文']*11)
            fields=client.embed_query_metadata({'knowledge_labels':['蒸发'],'grade':None})
        self.assertEqual(out.shape,(11,1024))
        self.assertEqual(out[1,0],2)
        self.assertEqual(len(requests),3)
        self.assertEqual(requests[-1]['parameters']['text_type'],'query')
        self.assertEqual(set(fields),{'knowledge_labels'})
        self.assertEqual(requests[0]['parameters']['dimension'],1024)

    def test_invalid_response_and_safe_errors(self):
        for response in [httpx.Response(401,text='private-key'),httpx.Response(200,json={'output':{'embeddings':[]}})]:
            client=self.client(lambda _:response)
            with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'offline'}):
                with self.assertRaises(EmbeddingError) as error: client.embed_query('查询')
            self.assertNotIn('private-key',str(error.exception))

    def test_validation_and_empty_no_key(self):
        client=self.client(lambda _:self.fail('network'))
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(client.embed_texts([]).shape,(0,1024))
            for texts in [[''],['中'*3000]]:
                with self.assertRaises(EmbeddingError): client.embed_texts(texts)
        for vectors in [[[0]*1024],[[float('nan')]*1024],[[1]*10]]:
            with self.assertRaises(EmbeddingError):validate_embeddings(vectors,1)

    def test_retry_transport_and_no_retry_auth(self):
        attempts=[]
        def handler(req):
            attempts.append(1)
            return httpx.Response(503,text='private')
        client=EmbeddingClient(Settings(max_retries=1),transport=httpx.MockTransport(handler),sleep=lambda _:None)
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'offline'}):
            with self.assertRaises(EmbeddingError):client.embed_query('问题')
        self.assertEqual(len(attempts),2)

    def test_duplicate_response_indices_rejected(self):
        client=self.client(lambda _:httpx.Response(200,json={'output':{'embeddings':[
            {'text_index':0,'embedding':[1]*1024}]*2}}))
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'offline'}):
            with self.assertRaises(EmbeddingError):client.embed_texts(['一','二'])

    def test_query_body_and_key_missing(self):
        from planrag.config import MissingAPIKeyError
        client=self.client(lambda _:self.fail('Should not call network'))
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(MissingAPIKeyError):client.embed_query('蒸发')

    def test_redirect_not_followed(self):
        calls=[]
        def handler(req):
            calls.append(str(req.url));return httpx.Response(302,headers={'location':'https://other.example'})
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'offline'}):
            with self.assertRaises(EmbeddingError):self.client(handler).embed_query('蒸发')
        self.assertEqual(len(calls),1)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'test.db'
        self.store=initialize_store(self.path);self.addCleanup(self.store.close)
        self.embedder=FakeEmbedder()

    def test_roundtrip_query_read_and_idempotence(self):
        doc=document()
        first=embed_and_store_documents([doc],self.store,self.embedder)
        second=embed_and_store_documents([doc],self.store,self.embedder)
        self.assertGreater(first['encoded_texts'],0)
        self.assertEqual(second['encoded_texts'],0)
        self.assertEqual(second['reused_units'],1)
        self.assertEqual(self.store.get_unit('u'),doc)
        self.assertEqual(len(self.store.load_unit_field_vectors({'subject':'科学'})),1)
        self.assertEqual(set(self.store.load_unit_field_vectors()[0]['field_vectors']),
                         {'knowledge_labels','knowledge_structure','metadata'})
        self.assertEqual(self.store.load_unit_field_vectors({'grade':'五年级'}),[])
        chunks=self.store.load_candidate_chunks(['u'])
        self.assertEqual(chunks[0]['page_content'],doc.page_content)
        self.assertEqual(chunks[0]['vector'].dtype,np.dtype('float32'))
        with initialize_store(self.path) as reopened:
            self.assertEqual(reopened.get_unit('u'),doc)

    def test_snapshot_removal_and_unrelated_resource_retained(self):
        docs=[document(uid='u'),document(uid='u2'),document(uid='x',rid='s')]
        embed_and_store_documents(docs,self.store,self.embedder)
        embed_and_store_documents([document('新正文')],self.store,self.embedder)
        self.assertIsNone(self.store.get_unit('u2'))
        self.assertIsNotNone(self.store.get_unit('x'))
        self.assertEqual(self.store.get_unit('u').page_content,'新正文')
        self.store.delete_resource('r')
        self.assertEqual(len(self.store.load_unit_field_vectors()),1)
        self.assertEqual(self.store.db.execute('PRAGMA foreign_key_check').fetchall(),[])

    def test_failed_encoding_preserves_old_snapshot(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        class Broken(FakeEmbedder):
            def embed_texts(self,*a,**k): raise EmbeddingError('offline')
        with self.assertRaises(EmbeddingError):
            embed_and_store_documents([document('变更')],self.store,Broken())
        self.assertEqual(self.store.get_unit('u'),document())
        self.assertEqual(self.store.db.execute('SELECT status FROM ingestion_runs ORDER BY rowid DESC').fetchone()[0],'failed')

    def test_transaction_failure_rolls_back_all_resources(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        self.store.db.execute("CREATE TRIGGER fail_publish BEFORE UPDATE ON resources BEGIN SELECT RAISE(ABORT,'test'); END")
        with self.assertRaises(Exception):embed_and_store_documents([document('变更')],self.store,self.embedder)
        self.assertEqual(self.store.get_unit('u'),document())
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM units').fetchone()[0],1)

    def test_policy_change_and_profile_mismatch(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        result=embed_and_store_documents([document()],self.store,self.embedder,
                                         metadata_policy=MetadataTextPolicy(fields=('knowledge_labels',)))
        self.assertGreater(result['encoded_texts'],0)
        self.assertEqual(set(self.store.load_unit_field_vectors()[0]['field_vectors']),{'knowledge_labels'})
        with self.assertRaises(ValueError): self.store.load_candidate_chunks(['u'],profile={'model':'wrong'})

    def test_duplicate_identity_and_query_does_not_write(self):
        with self.assertRaises(ValueError):embed_and_store_documents([document(),document()],self.store,self.embedder)
        embed_and_store_documents([document()],self.store,self.embedder)
        writes=self.store.db.total_changes
        with patch.dict(os.environ,{},clear=True):
            EmbeddingClient().embed_query_metadata({})
        self.store.load_candidate_chunks(['u']);self.store.load_unit_field_vectors()
        self.assertEqual(self.store.db.total_changes,writes)

    def test_corrupt_vectors_are_not_reused(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        with self.store.db:
            self.store.db.execute('UPDATE chunk_embeddings SET vector=?',(b'bad',))
        with self.assertRaises(ValueError):embed_and_store_documents([document()],self.store,self.embedder)

    def test_mixed_spaces_require_profile_selection(self):
        embed_and_store_documents([document()],self.store,self.embedder)
        second=FakeEmbedder();second.profile={**second.profile,'model':'other'}
        embed_and_store_documents([document(uid='u2',rid='r2')],self.store,second)
        with self.assertRaises(ValueError):self.store.load_unit_field_vectors()
        self.assertEqual(len(self.store.load_unit_field_vectors(profile=second.profile)),1)

    def test_manifest_loader_ignores_stale_files_and_rejects_paths(self):
        from planrag.ingest_cli import load_documents
        root=Path(self.temp.name)
        name='a'*64+'.document.json'
        (root/name).write_text(document().model_dump_json(),encoding='utf-8')
        (root/('b'*64+'.document.json')).write_text('invalid stale file',encoding='utf-8')
        manifest={'document_schema':'teaching-document-4.0','successful':True,
                  'units':[{'status':'success','output':name}]}
        (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        self.assertEqual(len(load_documents(root)),1)
        manifest['units'][0]['output']='../outside.document.json'
        (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        with self.assertRaises(ValueError):load_documents(root)


if __name__=='__main__':unittest.main()
