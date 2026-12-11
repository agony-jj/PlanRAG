"""Natural-language teaching request -> retrieval -> lesson -> DOCX."""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4
from contextlib import redirect_stdout
from planrag.services.annotation_batch import write_json
from planrag.services.lesson_request import parse_lesson_request, RequestParseResult
from planrag.schemas.lesson import LessonPlanRequest
from planrag.services.lesson_contracts import validate_lesson_request
from planrag.services.lesson_retrieval import retrieve_lesson_materials
from planrag.services.vector_store import SQLiteStore
from planrag.services.embedding import EmbeddingClient
from planrag.services.lesson_context import build_lesson_context
from planrag.services.lesson_generation import generate_lesson
from planrag.services.lesson_export import export_lesson_docx
from planrag.cli_defaults import DEFAULT_DATABASE, DEFAULT_UPLOADS, new_lesson_directory


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m planrag generate')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text'); group.add_argument('--text-file', type=Path)
    group.add_argument('--request', type=Path)
    parser.add_argument('--db', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--uploads-root', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--hard-filters', type=Path)
    parser.add_argument('--accept-defaults', action='store_true')
    parser.add_argument('--max-input-chars', type=int, default=60000)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir or new_lesson_directory()
    if args.uploads_root is None and args.db.resolve() == DEFAULT_DATABASE.resolve():
        args.uploads_root = DEFAULT_UPLOADS
    record = dict(run_id=uuid4().hex, status='running', stage='preflight', error_code=None,
                  content_review_required=True, output_dir=str(args.output_dir), database_path=str(args.db))
    created = False
    def event(stage, status):
        record['stage'] = stage
        item = dict(run_id=record['run_id'], stage=stage, event=status)
        with (args.output_dir/'execution.log').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item)+'\n')
        write_json(args.output_dir/'run.json', record)
        if not args.quiet: print(json.dumps(item), file=sys.stderr, flush=True)
    def finish(status, code, error=None):
        record.update(status=status, error_code=error)
        event(record['stage'], status)
        print(json.dumps(record, ensure_ascii=False)); return code
    try:
        if not args.db.is_file(): raise ValueError('database_missing')
        if args.output_dir.exists() and any(args.output_dir.iterdir()): raise ValueError('output_not_empty')
        args.output_dir.mkdir(parents=True, exist_ok=True); created = True
        event('request', 'started')
        if args.request:
            value = json.loads(args.request.read_text(encoding='utf-8-sig'))
            request = RequestParseResult.model_validate(value) if 'status' in value else LessonPlanRequest.model_validate(value)
        else:
            text = args.text_file.read_text(encoding='utf-8-sig') if args.text_file else args.text
            with redirect_stdout(sys.stderr): request = parse_lesson_request(text, accept_defaults=args.accept_defaults)
        write_json(args.output_dir/'request.json', request.model_dump(mode='json'))
        if isinstance(request, RequestParseResult):
            if request.status != 'ready' or request.questions or request.conflicts:
                record['questions'] = request.questions
                return finish('failed' if request.status == 'failed' else 'needs_input',
                              1 if request.status == 'failed' else 2, request.error_code)
            validate_lesson_request(request.request, require_ready=True)
        else: validate_lesson_request(request, require_ready=True)
        event('request', 'success'); event('retrieval', 'started')
        filters = json.loads(args.hard_filters.read_text(encoding='utf-8-sig')) if args.hard_filters else None
        with SQLiteStore(args.db, read_only=True) as store, redirect_stdout(sys.stderr):
            retrieved = retrieve_lesson_materials(request, store, EmbeddingClient(),
                        hard_filters=filters, uploads_root=args.uploads_root)
        write_json(args.output_dir/'query.json', retrieved['query'])
        write_json(args.output_dir/'retrieval.json', retrieved['retrieval'])
        if retrieved['status'] != 'success': return finish('no_results', 2)
        event('retrieval', 'success'); event('context', 'started')
        context = build_lesson_context(request, retrieved['retrieval'])
        write_json(args.output_dir/'context.json', context.model_dump(mode='json', exclude={'source_map'}))
        write_json(args.output_dir/'sources.json', context.source_map.model_dump(mode='json'))
        event('context', 'success'); event('generation', 'started')
        with redirect_stdout(sys.stderr): result = generate_lesson(context, max_input_chars=args.max_input_chars)
        write_json(args.output_dir/'generation.json', result.model_dump(mode='json', exclude={'lesson'}))
        if result.stage == 'validation':
            event('generation', 'success'); event('validation', 'started')
        if result.status != 'success':
            record['stage'] = result.stage
            return finish('failed', 1, result.error_code)
        write_json(args.output_dir/'lesson.json', result.lesson.model_dump(mode='json'))
        event('validation', 'success'); event('export', 'started')
        export_lesson_docx(result.lesson, context.source_map, args.output_dir/'lesson.docx', request=context.request)
        record['docx'] = str(args.output_dir/'lesson.docx')
        return finish('success', 0)
    except KeyboardInterrupt:
        if created: return finish('interrupted', 130, 'interrupted')
        print(json.dumps(dict(status='interrupted'))); return 130
    except Exception:
        record.update(status='failed', error_code='pipeline_failed')
        if created:
            try: return finish('failed', 1, 'pipeline_failed')
            except OSError: pass
        print(json.dumps(record)); return 1


if __name__ == '__main__': raise SystemExit(main())
