"""Candidate-only content cosine reranking. No query vector persistence."""
import json
import numpy as np
from planrag.schemas.annotation import TeachingDocument
from planrag.schemas.ingestion import RetrievalChunk
from planrag.schemas.retrieval import (ScreeningResult, DenseRerankPolicy, RankedChunk,
    DenseRerankResult, DenseQuery, ScreeningPolicy)
from planrag.services.vector_store import read_snapshot
from planrag.services.metadata_screening import rank_units_by_metadata


class RerankError(ValueError):
    def __init__(self, code):
        self.code=code
        super().__init__('Content reranking failed: ' + code)


def _normalized(vector, dimensions=None):
    try:
        array=np.asarray(vector,dtype=np.float64)
        if (array.ndim!=1 or array.size==0 or (dimensions is not None and array.size!=dimensions)
                or not np.isfinite(array).all()):
            raise ValueError()
        norm=np.linalg.norm(array)
        if not np.isfinite(norm) or norm==0: raise ValueError()
        return array/norm
    except (ValueError,TypeError,OverflowError):
        raise RerankError('invalid_vector') from None


def rerank_chunks_by_content(query_vector, chunks, top_k=20):
    """Pure function. Each candidate carries exact text, provenance and a stored vector."""
    policy=DenseRerankPolicy(dense_top_k=top_k)
    query=_normalized(query_vector)
    results=[]
    ids=set()
    for chunk in chunks:
        if chunk['chunk_id'] in ids: raise RerankError('duplicate_chunk')
        ids.add(chunk['chunk_id'])
        score=float(np.clip(query @ _normalized(chunk['vector'],len(query)),-1,1))
        # Explicit projection ensures vectors and internal profile do not enter serialized results.
        data={k:chunk[k] for k in RetrievalChunk.model_fields}
        results.append(RankedChunk(**data, generation=chunk['generation'],signature=chunk['signature'],
            metadata=chunk['metadata'],screening_score=chunk['screening_score'],score=score))
    results.sort(key=lambda c:(-c.score,c.chunk_id,c.unit_id,c.resource_id))
    return results[:policy.dense_top_k]


@read_snapshot
def _validate_screening_snapshot(store, screening):
    wanted={u.unit_id:u for u in screening.units}
    if len(wanted)!=len(screening.units): raise RerankError('duplicate_screened_unit')
    active={r['unit_id']:r for r in store._active_units() if r['unit_id'] in wanted}
    if set(active)!=set(wanted): raise RerankError('stale_screening_result')
    for uid,row in active.items():
        unit=wanted[uid]
        if (unit.resource_id!=row['resource_id'] or unit.generation!=row['generation']
                or unit.signature!=row['signature']):
            raise RerankError('stale_screening_result')
        if json.loads(row['profile_json'])!=screening.embedding_profile:
            raise RerankError('embedding_profile_mismatch')
    return active


@read_snapshot
def load_screened_chunks(store, screening):
    """Validate the stage-four snapshot and expand all its units atomically."""
    screening=ScreeningResult.model_validate_json(ScreeningResult.model_validate(screening).model_dump_json())
    active=_validate_screening_snapshot(store,screening)
    if not active: return []
    try:
        chunks=store.load_candidate_chunks(active,profile=screening.embedding_profile)
    except ValueError:
        raise RerankError('invalid_stored_vectors') from None
    scores={u.unit_id:u.score for u in screening.units}
    documents={uid:TeachingDocument.model_validate_json(row['document_json']) for uid,row in active.items()}
    expected=set()
    for uid,row in active.items():
        ids=store.db.execute('SELECT chunk_id FROM chunks WHERE generation=? AND unit_id=?',
                             (row['generation'],uid)).fetchall()
        if not ids: raise RerankError('incomplete_candidate_chunks')
        expected.update((uid,item['chunk_id']) for item in ids)
    if {(c['unit_id'],c['chunk_id']) for c in chunks}!=expected:
        raise RerankError('incomplete_candidate_chunks')
    for chunk in chunks:
        doc=documents[chunk['unit_id']]
        record=RetrievalChunk.model_validate({k:chunk[k] for k in RetrievalChunk.model_fields})
        if (record.resource_id!=doc.metadata.resource_id
                or record.page_content!=doc.page_content[record.start_char:record.end_char]):
            raise RerankError('chunk_source_mismatch')
        row=active[chunk['unit_id']]
        chunk.update(generation=row['generation'],signature=row['signature'],
                     metadata=doc.metadata.model_dump(),screening_score=scores[chunk['unit_id']])
    return chunks


def rerank_screened_units(semantic_query, screening, store, embedder, policy=None):
    if not isinstance(semantic_query,str) or not semantic_query.strip():
        raise RerankError('empty_semantic_query')
    screening=ScreeningResult.model_validate_json(ScreeningResult.model_validate(screening).model_dump_json())
    policy=DenseRerankPolicy.model_validate(policy or {})
    if embedder.profile!=screening.embedding_profile:
        raise RerankError('embedding_profile_mismatch')
    candidates=load_screened_chunks(store,screening)
    if candidates:
        # Only one content-query embedding; never encode resources again.
        query_vector=embedder.embed_query(semantic_query)
        _normalized(query_vector,screening.embedding_profile['dimensions'])
        ranked=rerank_chunks_by_content(query_vector,candidates,policy.dense_top_k)
        # No read transaction is held during the remote API call.
        _validate_screening_snapshot(store,screening)
    else:
        ranked=[]
    return DenseRerankResult(policy=policy,screening=screening,candidate_unit_count=len(screening.units),
                             candidate_chunk_count=len(candidates),chunks=ranked)


def screen_and_rerank(query, store, embedder, *, screening_policy=None, rerank_policy=None):
    query=DenseQuery.model_validate(query)
    screening=rank_units_by_metadata(query.screening_query,store,embedder,
                                     ScreeningPolicy.model_validate(screening_policy or {}))
    return rerank_screened_units(query.semantic_query,screening,store,embedder,rerank_policy)
