"""Exact three-group scoring over all filtered units; no field-wise Top-K."""
import numpy as np
from planrag.schemas.retrieval import (ScreeningQuery, ScreeningPolicy, ScreeningWeights,
    HardFilters, FieldSimilarity, FieldContribution, ScreenedUnit, ScreeningResult)
from planrag.schemas.ingestion import MetadataTextPolicy
from planrag.services.ingestion_text import flatten_metadata, build_metadata_texts
from planrag.services.vector_store import read_snapshot

GROUPS = ('knowledge_labels', 'knowledge_structure', 'metadata')


class ScreeningError(ValueError):
    def __init__(self, code):
        self.code=code
        super().__init__('Metadata screening failed: ' + code)


def apply_hard_filters(store, filters=None):
    filters=HardFilters.model_validate(filters or {})
    return store._active_units(filters.model_dump(exclude_none=True))


def _unit_vector(vector, dimensions):
    try:
        array=np.asarray(vector,dtype=np.float64)
        if array.shape!=(dimensions,) or not np.isfinite(array).all():
            raise ValueError()
        norm=np.linalg.norm(array)
        if norm==0 or not np.isfinite(norm): raise ValueError()
        return array/norm
    except (TypeError,ValueError,OverflowError):
        raise ScreeningError('invalid_vector') from None


def compute_field_similarities(query_vectors, candidates, *, dimensions=1024):
    if not set(query_vectors)<=set(GROUPS):
        raise ScreeningError('unsupported_group')
    normalized={f:_unit_vector(v,dimensions) for f,v in query_vectors.items()}
    result=[]
    seen=set()
    for candidate in candidates:
        if candidate['unit_id'] in seen: raise ScreeningError('duplicate_unit')
        seen.add(candidate['unit_id'])
        vectors=candidate['field_vectors']
        if not set(vectors)<=set(GROUPS): raise ScreeningError('legacy_field_layout')
        fields={}
        for field,q in normalized.items():
            if field not in vectors:
                fields[field]=FieldSimilarity(cosine=None,similarity=0,missing=True)
            else:
                cosine=float(np.clip(q @ _unit_vector(vectors[field],dimensions),-1,1))
                fields[field]=FieldSimilarity(cosine=cosine,similarity=(cosine+1)/2,missing=False)
        result.append({**{k:candidate[k] for k in ('unit_id','resource_id','generation','signature')},
                       'field_scores':fields})
    return result


def compute_metadata_scores(field_scores, weights):
    weights=ScreeningWeights.model_validate(weights).model_dump()
    result=[]
    for row in field_scores:
        fields=row['field_scores']
        denominator=sum(weights[f] for f in fields)
        if denominator<=0: raise ScreeningError('no_active_scoring_group')
        details={}
        for field,raw in fields.items():
            raw=FieldSimilarity.model_validate(raw)
            w=weights[field]/denominator
            details[field]=FieldContribution(**raw.model_dump(),normalized_weight=w,
                                             contribution=w*raw.similarity)
        score=float(np.clip(sum(f.contribution for f in details.values()),0,1))
        result.append(ScreenedUnit(**{k:row[k] for k in ('unit_id','resource_id','generation','signature')},
                                   score=score,field_scores=details))
    return result


def rank_units_by_metadata(query, store, embedder, policy):
    query=ScreeningQuery.model_validate(query)
    policy=ScreeningPolicy.model_validate(policy)
    weights=policy.weights.model_dump()
    texts=build_metadata_texts(flatten_metadata(query.embedding_metadata()))
    groups=[f for f in GROUPS if f in texts and weights[f]>0]
    if not groups: raise ScreeningError('no_active_scoring_group')
    # Read a consistent snapshot before any remote query embedding call.
    @read_snapshot
    def load(snapshot):
        filtered=apply_hard_filters(snapshot,query.hard_filters)
        candidates=snapshot.load_unit_field_vectors(
            query.hard_filters.model_dump(exclude_none=True),profile=embedder.profile)
        return len(filtered),candidates
    filtered_count,candidates=load(store)
    if candidates:
        vectors=embedder.embed_query_metadata(query.embedding_metadata(),MetadataTextPolicy(fields=tuple(groups)))
        if set(vectors)!=set(groups): raise ScreeningError('query_vector_group_mismatch')
        scores=compute_metadata_scores(compute_field_similarities(vectors,candidates,
            dimensions=embedder.profile['dimensions']),policy.weights)
        scores.sort(key=lambda r:(-r.score,r.unit_id,r.resource_id))
    else:
        scores=[]
    return ScreeningResult(policy=policy,active_groups=groups,filtered_unit_count=filtered_count,
        evaluated_unit_count=len(candidates),incompatible_unit_count=filtered_count-len(candidates),
        units=scores[:policy.metadata_top_k],embedding_profile=embedder.profile)
