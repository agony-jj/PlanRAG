"""Single-unit annotation orchestration. Returns annotations, never Documents."""

import json
import re
from typing import Literal

from pydantic import Field, ValidationError

from planrag.config import MissingAPIKeyError
from planrag.schemas.annotation import AnnotationPayload, AnnotationTrace, TeachingAnnotation
from planrag.schemas.context import AnnotationContext, AnnotationContextError
from planrag.schemas.parsing import Schema
from planrag.services.annotation_prompts import (
    PROMPT_VERSION, RepairIssue, build_annotation_prompt, build_repair_prompt,
)
from planrag.services.deepseek_chat import ChatCall, ChatError, DeepSeekChatClient


class AnnotationOptions(Schema):
    include_page_content: bool = False
    max_repairs: int = Field(default=1, ge=0, le=1)
    max_prompt_chars: int = Field(default=120000, ge=1)


class AnnotationAttempt(Schema):
    phase: Literal["initial", "repair"]
    prompt_fingerprint: str
    issues: list[RepairIssue] = Field(default_factory=list)
    call: ChatCall | None = None


class AnnotationRun(Schema):
    status: Literal["success", "failed"] = "failed"
    unit_id: str
    context_fingerprint: str
    prompt_version: str = PROMPT_VERSION
    annotation: AnnotationPayload | None = None
    attempts: list[AnnotationAttempt] = Field(default_factory=list)
    error_code: str | None = None
    # Successful validation does not mean human acceptance.
    trace: AnnotationTrace = Field(default_factory=AnnotationTrace)


class AnnotationError(RuntimeError):
    def __init__(self, result: AnnotationRun):
        self.result = result
        super().__init__(f"Annotation failed: {result.error_code}")


def _json_object(text):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate_json_key")
            value[key] = item
        return value
    def invalid_constant(_):
        raise ValueError("non_finite_json")
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("json_object_required")
    return value


def _schema_issues(exc):
    issues = []
    for error in exc.errors(include_input=False, include_context=False, include_url=False)[:20]:
        # Extra keys can themselves contain user data; do not echo them as paths.
        field = "" if error["type"] == "extra_forbidden" else ".".join(str(x) for x in error["loc"])
        if not re.fullmatch(r"[A-Za-z0-9_.\[\]-]{0,200}", field):
            field = ""
        issues.append(RepairIssue(code=error["type"], field=field))
    return issues


class AnnotationService:
    def __init__(self, client: DeepSeekChatClient | None = None, *, options: AnnotationOptions | None = None):
        self.client = client or DeepSeekChatClient()
        self.options = AnnotationOptions.model_validate((options or AnnotationOptions()).model_dump())

    def annotate_unit(self, context: AnnotationContext) -> AnnotationPayload:
        result = self.run(context)
        if result.status != "success":
            raise AnnotationError(result)
        return result.annotation

    def run(self, context: AnnotationContext) -> AnnotationRun:
        # Invalid caller context is an input error, not a failed model annotation.
        context = AnnotationContext.model_validate_json(context.model_dump_json())
        outcome = AnnotationRun(unit_id=context.unit_id, context_fingerprint=context.fingerprint)
        outcome.trace.requested_model = self.client.settings.deepseek_model
        outcome.trace.prompt_version = PROMPT_VERSION
        previous, issues = None, []
        for index in range(self.options.max_repairs + 1):
            kwargs = dict(include_page_content=self.options.include_page_content,
                          max_prompt_chars=self.options.max_prompt_chars)
            try:
                prompt = (build_annotation_prompt(context, **kwargs) if index == 0 else
                          build_repair_prompt(context, previous, issues, **kwargs))
            except ValueError:
                outcome.error_code = "prompt_invalid_or_too_large"
                return outcome
            attempt = AnnotationAttempt(phase="initial" if index == 0 else "repair", prompt_fingerprint=prompt.fingerprint)
            outcome.attempts.append(attempt)
            start = len(self.client.calls)
            try:
                reply = self.client.complete(prompt.messages, json_mode=True)
            except (ChatError, MissingAPIKeyError) as exc:
                outcome.error_code = exc.code if isinstance(exc, ChatError) else "missing_api_key"
                return outcome
            finally:
                if len(self.client.calls) > start:
                    attempt.call = self.client.calls[-1].model_copy(deep=True)
                    outcome.trace.response_model = attempt.call.response_model
            previous = reply.content  # Only final content, never reasoning_content.
            try:
                data = _json_object(previous)
            except (ValueError, RecursionError):
                issues = [RepairIssue(code="invalid_json_object")]
            else:
                try:
                    if self.options.include_page_content:
                        annotation = AnnotationPayload.model_validate(data)
                    else:
                        semantic = TeachingAnnotation.model_validate(data)
                        annotation = AnnotationPayload(page_content=context.page_content, **semantic.model_dump())
                    annotation = context.validate_annotation(annotation)
                except ValidationError as exc:
                    issues = _schema_issues(exc)
                except AnnotationContextError as exc:
                    issues = [RepairIssue(code=exc.code, field=exc.field)]
                else:
                    outcome.status, outcome.annotation = "success", annotation
                    return outcome
            attempt.issues = issues
        outcome.error_code = "annotation_validation_failed"
        outcome.trace.review_status = "needs_review"
        return outcome


def annotate_unit(context: AnnotationContext, *, client: DeepSeekChatClient | None = None,
                  options: AnnotationOptions | None = None) -> AnnotationPayload:
    return AnnotationService(client, options=options).annotate_unit(context)
