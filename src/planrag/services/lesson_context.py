"""Deterministic lesson context assembly; no model calls or database writes."""
import json
from pydantic import Field
from planrag.schemas.parsing import Schema
from planrag.schemas.annotation import Text
from planrag.schemas.lesson import LessonPlanRequest, LessonSource, LessonSourceMap
from planrag.schemas.retrieval import RetrievalResult
from planrag.services.lesson_request import RequestParseResult
from planrag.services.lesson_contracts import validate_lesson_request, resolve_template


class LessonMaterial(Schema):
    source_id: Text
    page_content: Text


class LessonGenerationContext(Schema):
    version: str = 'lesson-context-1.0'
    request: LessonPlanRequest
    materials: list[LessonMaterial] = Field(min_length=1)
    source_map: LessonSourceMap


def build_lesson_context(request, retrieval):
    """Accept a ready parse result or a caller-confirmed request and selected hits."""
    if isinstance(request, dict) and 'status' in request:
        request = RequestParseResult.model_validate(request)
    if isinstance(request, RequestParseResult):
        if request.status != 'ready' or request.questions or request.conflicts:
            raise ValueError('request_not_ready')
        request = request.request
    request = validate_lesson_request(request, require_ready=True)
    retrieval = RetrievalResult.model_validate(
        retrieval.model_dump() if isinstance(retrieval, RetrievalResult) else retrieval)
    if not retrieval.hits:
        raise ValueError('no_retrieval_materials')
    materials, sources = [], {}
    for hit in retrieval.hits:
        if hit.evidence_id in sources:
            raise ValueError('duplicate_source_id')
        materials.append(LessonMaterial(source_id=hit.evidence_id, page_content=hit.chunk.page_content))
        sources[hit.evidence_id] = []
        for source in hit.sources:
            if source.chunk.page_content != hit.chunk.page_content:
                raise ValueError('source_content_mismatch')
            sources[hit.evidence_id].append(LessonSource(
                resource_id=source.chunk.resource_id, unit_id=source.chunk.unit_id,
                chunk_id=source.chunk.chunk_id, provenance=source.provenance,
                location_status=source.location_status))
    return LessonGenerationContext(request=request, materials=materials,
                                   source_map=LessonSourceMap(sources=sources))


def generation_payload(context):
    """Keep filesystem paths, scores, vectors and API records out of model input."""
    context = LessonGenerationContext.model_validate(
        context.model_dump() if isinstance(context, LessonGenerationContext) else context)
    ids = [m.source_id for m in context.materials]
    if len(set(ids)) != len(ids) or set(ids) != set(context.source_map.sources):
        raise ValueError('material_source_map_mismatch')
    validate_lesson_request(context.request, require_ready=True)
    return dict(request=context.request.model_dump(mode='json'),
                template=resolve_template(context.request.template_id),
                materials=[m.model_dump() for m in context.materials])


def serialize_payload(context):
    return json.dumps(generation_payload(context), ensure_ascii=False, separators=(',', ':'))
