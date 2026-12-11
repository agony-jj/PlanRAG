"""Lesson request, generation output and provenance contracts (no API calls)."""
from typing import Annotated, Literal
from pydantic import Field, model_validator
from planrag.schemas.parsing import Schema
from planrag.schemas.annotation import Text, OrganizationPattern, DocumentProvenance

Positive = Annotated[int, Field(gt=0, strict=True)]


class TeachingPreferences(Schema):
    teaching_methods: list[Text] = Field(default_factory=list)
    organization_patterns: list[OrganizationPattern] = Field(default_factory=list)
    required_activities: list[Text] = Field(default_factory=list)


class LessonPlanRequest(Schema):
    user_input: Text
    topic: Text | None = None
    subject: Text | None = None
    grade: Text | None = None
    textbook: Text | None = None
    lesson_count: Positive | None = None
    duration_minutes: Positive | None = None
    learner_context: Text | None = None
    teaching_goals: list[Text] = Field(default_factory=list)
    teaching_preferences: TeachingPreferences = Field(default_factory=TeachingPreferences)
    additional_requirements: list[Text] = Field(default_factory=list)
    template_id: Literal['standard_lesson_plan_v1'] = 'standard_lesson_plan_v1'


class BasicInfo(Schema):
    topic: Text
    subject: Text
    grade: Text
    textbook: Text | None
    lesson_count: Positive
    duration_minutes: Positive


class CitedText(Schema):
    content: Text
    source_ids: list[Text]


class Objective(CitedText):
    id: Text


class Preparation(Schema):
    teacher: list[Text]
    student: list[Text]


class Activity(Schema):
    id: Text
    name: Text
    duration_minutes: Positive
    teaching_role: Text
    teaching_methods: list[Text]
    objective_ids: list[Text]
    teacher_activity: Text
    student_activity: Text
    design_intent: Text
    assessment: Text
    exercise_ids: list[Text]
    source_ids: list[Text]


class Period(Schema):
    period_index: Positive
    title: Text
    activities: list[Activity] = Field(min_length=1)


class Exercise(Schema):
    id: Text
    purpose: Text
    question: Text
    answer: Text
    explanation: Text
    objective_ids: list[Text]
    source_ids: list[Text]


class Homework(Schema):
    instructions: list[Text]
    exercise_ids: list[Text]


class LessonPlan(Schema):
    schema_version: Literal['lesson-plan-1.0'] = 'lesson-plan-1.0'
    title: Text
    basic_info: BasicInfo
    learner_analysis: CitedText
    teaching_objectives: list[Objective] = Field(min_length=1)
    key_points: list[CitedText] = Field(min_length=1)
    difficult_points: list[CitedText] = Field(min_length=1)
    preparation: Preparation
    periods: list[Period] = Field(min_length=1)
    exercises: list[Exercise]
    homework: Homework
    board_plan: Text
    reflection_prompts: list[Text] = Field(min_length=1)
    assumptions: list[Text]

    @model_validator(mode='after')
    def check_consistency(self):
        activities = [a for p in self.periods for a in p.activities]
        def ids(items):
            values = [x.id for x in items]
            if len(values) != len(set(values)):
                raise ValueError('duplicate_id')
            return set(values)
        goals, exercises = ids(self.teaching_objectives), ids(self.exercises)
        ids(activities)
        if [p.period_index for p in self.periods] != list(range(1, self.basic_info.lesson_count + 1)):
            raise ValueError('period_count_or_order')
        for period in self.periods:
            if sum(a.duration_minutes for a in period.activities) != self.basic_info.duration_minutes:
                raise ValueError('period_duration_mismatch')
        covered = set()
        for item in [*activities, *self.exercises]:
            if not set(item.objective_ids) <= goals:
                raise ValueError('unknown_objective')
            covered.update(item.objective_ids)
        if covered != goals:
            raise ValueError('uncovered_objective')
        for item in [*activities, self.homework]:
            if not set(item.exercise_ids) <= exercises:
                raise ValueError('unknown_exercise')
        return self


class LessonSource(Schema):
    resource_id: Text
    unit_id: Text
    chunk_id: Text
    provenance: DocumentProvenance | None = None
    location_status: Literal['resolved', 'id_only']

    @model_validator(mode='after')
    def check_location(self):
        if (self.location_status == 'resolved') != (self.provenance is not None):
            raise ValueError('location_status_mismatch')
        return self


class LessonSourceMap(Schema):
    schema_version: Literal['lesson-sources-1.0'] = 'lesson-sources-1.0'
    sources: dict[Annotated[str, Field(pattern=r'^R[1-9][0-9]*$')], Annotated[list[LessonSource], Field(min_length=1)]]


class DefaultApplied(Schema):
    field: Literal['lesson_count', 'duration_minutes']
    value: Positive
    reason: Text


class GenerationStage(Schema):
    name: Literal['request', 'retrieval', 'context', 'generation', 'validation', 'export']
    status: Literal['pending', 'running', 'success', 'failed', 'skipped'] = 'pending'
    error_code: Text | None = None
    artifact_refs: list[Text] = Field(default_factory=list)


class LessonGenerationRun(Schema):
    schema_version: Literal['lesson-run-1.0'] = 'lesson-run-1.0'
    run_id: Text
    status: Literal['pending', 'running', 'needs_input', 'success', 'failed'] = 'pending'
    request: LessonPlanRequest
    defaults_applied: list[DefaultApplied] = Field(default_factory=list)
    stages: list[GenerationStage] = Field(default_factory=list)
