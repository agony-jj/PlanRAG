"""Confirmed lesson requirements -> existing three-group retrieval."""
import json
from pathlib import Path
from typing import get_args
from planrag.schemas.context import AnnotationContext
from planrag.schemas.retrieval import DenseQuery, HardFilters, QueryMetadata
from planrag.services.lesson_contracts import validate_lesson_request
from planrag.services.lesson_request import RequestParseResult
from planrag.services.retrieval_selection import retrieve


def build_retrieval_query(request, *, hard_filters=None):
    if isinstance(request, RequestParseResult):
        if request.status != 'ready' or request.questions or request.conflicts:
            raise ValueError('request_not_ready')
        request = request.request
    request = validate_lesson_request(request, require_ready=True)
    prefs = request.teaching_preferences
    methods = list(dict.fromkeys(prefs.teaching_methods))
    annotation = QueryMetadata.model_fields['teaching_method'].annotation
    allowed = [value for branch in get_args(annotation) for value in get_args(branch)]
    # Existing metadata supports one controlled method. Preserve multiple or novel
    # methods in body query instead of inventing enum values or picking one.
    method = methods[0] if len(methods) == 1 and methods[0] in allowed else None
    structure = None
    if prefs.organization_patterns:
        patterns = list(dict.fromkeys(prefs.organization_patterns))
        structure = dict(organization_patterns=patterns, description='；'.join(patterns), outline=[])
    semantic = {'主题': request.topic, '学科': request.subject, '年级': request.grade,
                '教学目标': request.teaching_goals, '学情': request.learner_context,
                '教学方法': methods, '组织方式': prefs.organization_patterns,
                '需要的活动': prefs.required_activities}
    return DenseQuery(semantic_query=json.dumps({k:v for k,v in semantic.items() if v}, ensure_ascii=False),
        screening_query=dict(knowledge_labels=[request.topic], knowledge_structure=structure,
            metadata=dict(subject=request.subject, grade=request.grade, teaching_method=method),
            hard_filters=HardFilters.model_validate(hard_filters or {})))


def load_upload_source_catalog(directory, store):
    """Read manifest-listed contexts only; match active document text and IDs.

    Accept one run or an upload root. Prefer newest compatible run; don't scan
    caches, raw model responses or stale unlisted context files.
    """
    root = Path(directory).resolve()
    manifests = [root / 'run.json'] if (root / 'run.json').is_file() else list(root.glob('*/run.json'))
    if not manifests: raise ValueError('upload_runs_not_found')
    active = {r['unit_id']: json.loads(r['document_json']) for r in store._active_units()}
    catalog = {}
    def contained(path):
        path = path.resolve(); path.relative_to(root); return path
    for path in sorted(manifests, key=lambda p:(p.stat().st_mtime_ns, str(p)), reverse=True):
        run = json.loads(path.read_text(encoding='utf-8'))
        for resource in run['resources']:
            if resource['status'] != 'success': continue
            for stage in resource['stages']:
                if stage['name'] != 'context' or stage['status'] != 'success': continue
                for ref in stage['artifacts']:
                    if not ref.endswith('.context.json'): continue
                    ctx = AnnotationContext.model_validate_json(contained(path.parent / ref).read_text(encoding='utf-8'))
                    doc = active.get(ctx.unit_id)
                    if doc is None or doc['page_content'] != ctx.page_content or doc['metadata']['resource_id'] != ctx.document_source.resource_id:
                        continue
                    catalog.setdefault(ctx.unit_id, dict(page_content=ctx.page_content,
                        provenance=ctx.document_source.model_dump(exclude={'evidence_sources'})))
    return catalog


def retrieve_lesson_materials(request, store, embedder, *, hard_filters=None, uploads_root=None):
    query = build_retrieval_query(request, hard_filters=hard_filters)
    catalog = load_upload_source_catalog(uploads_root, store) if uploads_root else None
    result = retrieve(query, store, embedder, source_catalog=catalog)
    return dict(status='success' if result.hits else 'no_results', query=query.model_dump(mode='json'),
                retrieval=result.model_dump(mode='json'))
