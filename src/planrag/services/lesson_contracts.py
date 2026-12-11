"""Deterministic contract checks; semantic quality checks belong to later stages."""
from copy import deepcopy
from planrag.schemas.lesson import LessonPlanRequest, LessonPlan, LessonSourceMap, DefaultApplied

TEMPLATE = dict(template_id='standard_lesson_plan_v1', version='1.0',
    sections=['basic_info', 'learner_analysis', 'teaching_objectives', 'key_points',
              'difficult_points', 'preparation', 'periods', 'exercises', 'homework',
              'board_plan', 'reflection_prompts'],
    activity_columns=['name', 'duration_minutes', 'teacher_activity', 'student_activity', 'design_intent', 'assessment'],
    source_appendix=True, title='通用教学设计', page_size='A4', orientation='portrait')


def resolve_template(template_id='standard_lesson_plan_v1'):
    if template_id != TEMPLATE['template_id']:
        raise ValueError('unknown_template')
    return deepcopy(TEMPLATE)


def validate_lesson_request(value, *, require_ready=False):
    request = LessonPlanRequest.model_validate(value.model_dump() if isinstance(value, LessonPlanRequest) else value)
    missing = [f for f in ('topic', 'subject', 'grade', 'lesson_count', 'duration_minutes') if getattr(request, f) is None]
    if require_ready and missing:
        raise ValueError('missing_required_fields: ' + ','.join(missing))
    return request


def apply_request_defaults(value, *, accept_defaults=False):
    request = validate_lesson_request(value)
    records = []
    if accept_defaults:
        for field, default in [('lesson_count', 1), ('duration_minutes', 40)]:
            if getattr(request, field) is None:
                setattr(request, field, default)
                records.append(DefaultApplied(field=field, value=default, reason='已显式接受系统课时默认值'))
    return request, records


def validate_lesson_plan(value, *, request=None, sources=None):
    plan = LessonPlan.model_validate(value.model_dump() if isinstance(value, LessonPlan) else value)
    if request is not None:
        request = validate_lesson_request(request, require_ready=True)
        for field in ('topic', 'subject', 'grade', 'textbook', 'lesson_count', 'duration_minutes'):
            if getattr(plan.basic_info, field) != getattr(request, field):
                raise ValueError('request_mismatch: ' + field)
    cited = [plan.learner_analysis, *plan.teaching_objectives, *plan.key_points, *plan.difficult_points,
             *plan.exercises, *[a for p in plan.periods for a in p.activities]]
    source_ids = {sid for item in cited for sid in item.source_ids}
    if sources is None:
        if source_ids:
            raise ValueError('source_map_required')
    else:
        mapping = LessonSourceMap.model_validate(sources.model_dump() if isinstance(sources, LessonSourceMap) else sources)
        if not source_ids <= mapping.sources.keys():
            raise ValueError('unknown_source')
    return plan
