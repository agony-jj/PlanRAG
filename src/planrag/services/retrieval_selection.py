"""Exact duplicate grouping, content MMR and traceable result assembly."""
import hashlib
import json
from pathlib import Path
import numpy as np
from planrag.schemas.annotation import DocumentProvenance
from planrag.schemas.context import AnnotationContext
from planrag.schemas.retrieval import (RankedChunk,SelectionPolicy,MMRTrace,SelectedCandidate,
    ResultSource,RetrievalHit,DisplayPassage,RetrievalResult,DenseRerankResult)
from planrag.services.content_reranking import (_normalized,load_screened_chunks,screen_and_rerank)
from planrag.services.vector_store import read_snapshot


class SelectionError(ValueError):
    def __init__(self,code):
        self.code=code
        super().__init__('Retrieval selection failed: '+code)


def _ranked(candidate):
    return RankedChunk.model_validate({k:candidate[k] for k in RankedChunk.model_fields})


def deduplicate_candidates(candidates):
    """Exact UTF-8 text only: no whitespace normalization or semantic collapse."""
    by_id={}
    for candidate in candidates:
        record=_ranked(candidate)
        if record.chunk_id in by_id:
            previous=by_id[record.chunk_id]
            if (_ranked(previous)!=record or not np.array_equal(previous['vector'],candidate['vector'])):
                raise SelectionError('conflicting_duplicate_chunk')
        else:
            by_id[record.chunk_id]=candidate
    ordered=sorted(by_id.values(),key=lambda c:(-c['score'],c['chunk_id'],c['unit_id'],c['resource_id']))
    groups={}
    for candidate in ordered:
        text=candidate['page_content']
        key=hashlib.sha256(text.encode('utf-8')).hexdigest()
        if key not in groups:
            groups[key]={**candidate,'members':[]}
        elif groups[key]['page_content']!=text:
            raise SelectionError('text_hash_collision')
        groups[key]['members'].append(_ranked(candidate))
    return list(groups.values())


def select_mmr(candidates,top_k=5,lambda_=0.7):
    """Reuse query/content cosine in score; no second query embedding is needed."""
    policy=SelectionPolicy(final_top_k=top_k,mmr_lambda=lambda_)
    if not candidates:return []
    normalized={}
    records={}
    dimension=None
    for candidate in candidates:
        record=_ranked(candidate)
        if record.chunk_id in records:raise SelectionError('duplicate_mmr_candidate')
        v=_normalized(candidate['vector'],dimension)
        dimension=len(v)
        normalized[record.chunk_id]=v
        records[record.chunk_id]=candidate
    selected=[]
    selected_traces={}
    remaining=set(records)
    while remaining and len(selected)<policy.final_top_k:
        traces={}
        for cid in remaining:
            relevance=(records[cid]['score']+1)/2
            redundancy=max((float(np.clip(normalized[cid]@normalized[s],-1,1))+1)/2
                           for s in selected) if selected else 0.0
            score=policy.mmr_lambda*relevance-(1-policy.mmr_lambda)*redundancy
            traces[cid]=(relevance,redundancy,score)
        # The first item is always the most relevant, including when lambda=0.
        best=min(remaining,key=lambda cid:(-(traces[cid][2] if selected else traces[cid][0]),
                                          -records[cid]['score'],cid))
        relevance,redundancy,score=traces[best]
        selected.append(best);remaining.remove(best)
        selected_traces[best]=MMRTrace(selection_rank=len(selected),relevance=relevance,
                                       redundancy=redundancy,mmr_score=score)
    return [SelectedCandidate(representative=_ranked(records[cid]),
        members=records[cid].get('members',[_ranked(records[cid])]),
        mmr=selected_traces[cid]) for cid in selected]


def load_source_catalog(directory):
    """Read contexts, never model evidence into retrieval results."""
    root=Path(directory)
    paths=sorted(root.glob('*.context.json')) or sorted(root.glob('*.json'))
    if not paths:raise SelectionError('empty_source_catalog')
    catalog={}
    for path in paths:
        ctx=AnnotationContext.model_validate_json(path.read_text(encoding='utf-8'))
        entry={'page_content':ctx.page_content,'provenance':ctx.document_source.model_dump(exclude={'evidence_sources'})}
        if ctx.unit_id in catalog and catalog[ctx.unit_id]!=entry:
            raise SelectionError('conflicting_source_catalog')
        catalog[ctx.unit_id]=entry
    return catalog


@read_snapshot
def _assemble_results(store,selected,*,source_catalog=None,merge_overlaps=True):
    catalog=source_catalog or {}
    hits=[]
    units={}
    active={r['unit_id']:r for r in store._active_units()}
    for selection in selected:
        selection=SelectedCandidate.model_validate(selection)
        sources=[]
        for member in selection.members:
            row=active.get(member.unit_id)
            if row is None or row['generation']!=member.generation or row['signature']!=member.signature:
                raise SelectionError('stale_selected_result')
            doc=units.setdefault(member.unit_id,store.get_unit(member.unit_id))
            stored=store.db.execute('SELECT chunk_json FROM chunks WHERE generation=? AND chunk_id=?',
                                   (member.generation,member.chunk_id)).fetchone()
            if (not stored or any(json.loads(stored[0])[k]!=getattr(member,k) for k in
                    ('unit_id','resource_id','chunk_index','start_char','end_char','page_content'))
                    or member.metadata!=doc.metadata):
                raise SelectionError('selected_chunk_mismatch')
            provenance=None
            if member.unit_id in catalog:
                entry=catalog[member.unit_id]
                provenance=DocumentProvenance.model_validate(entry['provenance'])
                if (entry['page_content']!=doc.page_content or provenance.unit_id!=member.unit_id
                        or provenance.resource_id!=member.resource_id):
                    raise SelectionError('source_catalog_mismatch')
            sources.append(ResultSource(chunk=member,provenance=provenance,
                                        location_status='resolved' if provenance else 'id_only'))
        if not any(s.chunk==selection.representative for s in sources):
            raise SelectionError('representative_not_in_sources')
        if any(s.chunk.page_content!=selection.representative.page_content for s in sources):
            raise SelectionError('duplicate_text_mismatch')
        hits.append(RetrievalHit(evidence_id=f'R{len(hits)+1}',chunk=selection.representative,
                                 mmr=selection.mmr,sources=sources))
    spans=[]
    for hit in hits:
        for source in hit.sources:
            c=source.chunk
            spans.append(dict(resource_id=c.resource_id,unit_id=c.unit_id,start_char=c.start_char,
                end_char=c.end_char,chunk_ids=[c.chunk_id],evidence_ids=[hit.evidence_id]))
    spans.sort(key=lambda s:(s['resource_id'],s['unit_id'],s['start_char'],s['end_char']))
    merged=[]
    for span in spans:
        if (merge_overlaps and merged and merged[-1]['unit_id']==span['unit_id']
                and span['start_char']<merged[-1]['end_char']):
            previous=merged[-1]
            previous['end_char']=max(previous['end_char'],span['end_char'])
            for field in ('chunk_ids','evidence_ids'):
                previous[field]=list(dict.fromkeys(previous[field]+span[field]))
        else:merged.append(span)
    passages=[DisplayPassage(**span,page_content=units[span['unit_id']].page_content[
        span['start_char']:span['end_char']]) for span in merged]
    return hits,passages


def assemble_results(selected,store,*,source_catalog=None,merge_overlaps=True):
    return _assemble_results(store,selected,source_catalog=source_catalog,merge_overlaps=merge_overlaps)


@read_snapshot
def _finalize_retrieval(store,reranking,policy=None,*,source_catalog=None):
    reranking=DenseRerankResult.model_validate_json(DenseRerankResult.model_validate(reranking).model_dump_json())
    policy=SelectionPolicy.model_validate(policy or {})
    loaded={c['chunk_id']:c for c in load_screened_chunks(store,reranking.screening)}
    if (reranking.candidate_chunk_count!=len(loaded)
            or reranking.candidate_unit_count!=len(reranking.screening.units)
            or len(reranking.chunks)!=min(reranking.policy.dense_top_k,len(loaded))):
        raise SelectionError('incomplete_reranking_result')
    candidates=[]
    seen=set()
    for chunk in reranking.chunks:
        if chunk.chunk_id in seen:raise SelectionError('duplicate_ranked_chunk')
        seen.add(chunk.chunk_id)
        stored=loaded.get(chunk.chunk_id)
        if stored is None:raise SelectionError('ranked_chunk_outside_candidates')
        for field in RankedChunk.model_fields:
            if field=='score':continue
            actual=stored[field]
            expected=getattr(chunk,field)
            if field=='metadata':expected=expected.model_dump()
            if actual!=expected:raise SelectionError('ranked_chunk_mismatch')
        candidates.append({**stored,'score':chunk.score})
    dedup=deduplicate_candidates(candidates)
    selected=select_mmr(dedup,policy.final_top_k,policy.mmr_lambda)
    hits,passages=assemble_results(selected,store,source_catalog=source_catalog,
                                   merge_overlaps=policy.merge_overlapping_passages)
    return RetrievalResult(policy=policy,reranking=reranking,deduplicated_candidate_count=len(dedup),
        removed_duplicate_count=len(candidates)-len(dedup),
        unresolved_source_count=sum(s.location_status=='id_only' for h in hits for s in h.sources),
        hits=hits,display_passages=passages)


def finalize_retrieval(reranking,store,policy=None,*,source_catalog=None):
    return _finalize_retrieval(store,reranking,policy,source_catalog=source_catalog)


def retrieve(query,store,embedder,*,screening_policy=None,rerank_policy=None,
             selection_policy=None,source_catalog=None):
    reranking=screen_and_rerank(query,store,embedder,screening_policy=screening_policy,rerank_policy=rerank_policy)
    return finalize_retrieval(reranking,store,selection_policy,source_catalog=source_catalog)
