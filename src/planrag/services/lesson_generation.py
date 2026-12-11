"""Generate once, then validate in Python. No model self-check or repair loop."""
import json
from typing import Literal
from pydantic import Field, ValidationError
from planrag.config import MissingAPIKeyError
from planrag.schemas.parsing import Schema
from planrag.schemas.lesson import LessonPlan
from planrag.services.lesson_context import LessonGenerationContext
from planrag.services.lesson_prompts import build_lesson_messages, PROMPT_VERSION
from planrag.services.lesson_contracts import validate_lesson_plan
from planrag.services.deepseek_chat import DeepSeekChatClient, ChatCall, ChatError


class LessonGenerationResult(Schema):
    status: Literal['success', 'failed'] = 'failed'
    stage: Literal['context', 'generation', 'validation'] = 'context'
    prompt_version: str = PROMPT_VERSION
    lesson: LessonPlan | None = None
    error_code: str | None = None
    validation_codes: list[str] = Field(default_factory=list)
    validation_errors: list[dict] = Field(default_factory=list)
    calls: list[ChatCall] = Field(default_factory=list)
    content_review_required: bool = True


def parse_lesson_output(text, *, request, sources):
    """Strict JSON plus existing deterministic contracts. Never execute model text."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError('nonfinite_json')

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    return validate_lesson_plan(value, request=request, sources=sources)


def generate_lesson(context, *, client=None, max_input_chars=60000):
    result = LessonGenerationResult()
    try:
        context = LessonGenerationContext.model_validate(
            context.model_dump() if isinstance(context, LessonGenerationContext) else context)
        messages = build_lesson_messages(context, max_input_chars=max_input_chars)
    except (ValueError, TypeError):
        result.error_code = 'invalid_generation_context'
        return result
    client = client if client is not None else DeepSeekChatClient()
    start = len(client.calls)
    result.stage = 'generation'
    try:
        response = client.complete(messages, json_mode=True)
        result.stage = 'validation'
        result.lesson = parse_lesson_output(response.content, request=context.request,
                                           sources=context.source_map)
        result.status = 'success'
    except MissingAPIKeyError:
        result.error_code = 'missing_api_key'
    except ChatError as exc:
        result.error_code = exc.code
    except ValidationError as exc:
        result.error_code = 'invalid_lesson_output'
        # Types only: Pydantic input/context may contain generated text or exceptions.
        result.validation_codes = sorted({e['type'] for e in exc.errors()})
        schema = LessonPlan.model_json_schema()
        known_fields = set(schema.get('properties', {}))
        for definition in schema.get('$defs', {}).values():
            known_fields.update(definition.get('properties', {}))
        # Do not persist arbitrary model-generated keys, values, or exception text.
        result.validation_errors = [dict(
            code=e['type'],
            path=[part if isinstance(part, int) or part in known_fields else '<unknown_field>'
                  for part in e['loc']]) for e in exc.errors()]
        contracts = {'duplicate_id', 'period_count_or_order', 'period_duration_mismatch',
                     'unknown_objective', 'uncovered_objective', 'unknown_exercise'}
        for error in exc.errors():
            code = str(error.get('ctx', {}).get('error', ''))
            if code in contracts:
                result.validation_codes.append(code)
    except (ValueError, TypeError) as exc:
        result.error_code = 'invalid_lesson_output' if result.stage == 'validation' else 'generation_failed'
        safe = {'duplicate_json_key', 'nonfinite_json', 'unknown_source', 'source_map_required'}
        safe.update('request_mismatch: ' + field for field in
                    ('topic', 'subject', 'grade', 'textbook', 'lesson_count', 'duration_minutes'))
        code = str(exc)
        result.validation_codes = [code if code in safe else 'json_or_contract_error']
    except Exception:
        result.error_code = 'generation_failed'
    finally:
        result.calls = client.calls[start:]
    return result
