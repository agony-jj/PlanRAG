"""Natural-language request or confirmed structured request -> lesson materials."""
import argparse
import json
from pathlib import Path
from planrag.schemas.lesson import LessonPlanRequest
from planrag.services.lesson_request import parse_lesson_request, RequestParseResult
from planrag.services.lesson_retrieval import retrieve_lesson_materials
from planrag.services.vector_store import SQLiteStore
from planrag.services.embedding import EmbeddingClient
from planrag.services.annotation_batch import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text')
    group.add_argument('--request', type=Path)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--uploads-root', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--hard-filters', type=Path, help='Explicit exact-match constraints JSON')
    parser.add_argument('--accept-defaults', action='store_true')
    args = parser.parse_args(argv)
    try:
        if not args.db.is_file(): raise ValueError('database_missing')
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('output_directory_not_empty')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.text:
            request = parse_lesson_request(args.text, accept_defaults=args.accept_defaults)
        else:
            data = json.loads(args.request.read_text(encoding='utf-8-sig'))
            request = RequestParseResult.model_validate(data) if 'status' in data else LessonPlanRequest.model_validate(data)
        write_json(args.output_dir / 'request.json', request.model_dump(mode='json'))
        if isinstance(request, RequestParseResult) and request.status != 'ready':
            print(json.dumps(dict(status=request.status, questions=request.questions, error_code=request.error_code), ensure_ascii=False))
            return 2 if request.status == 'needs_input' else 1
        filters = json.loads(args.hard_filters.read_text(encoding='utf-8-sig')) if args.hard_filters else None
        with SQLiteStore(args.db, read_only=True) as store:
            # Existing-store initialization can run CREATE IF NOT EXISTS; prohibit
            # changes during actual retrieval and never create a missing database.
            store.db.execute('PRAGMA query_only=ON')
            result = retrieve_lesson_materials(request, store, EmbeddingClient(), hard_filters=filters, uploads_root=args.uploads_root)
        write_json(args.output_dir / 'query.json', result['query'])
        write_json(args.output_dir / 'retrieval.json', result['retrieval'])
        write_json(args.output_dir / 'result.json', dict(status=result['status'], hits=len(result['retrieval']['hits'])))
        print(json.dumps(dict(status=result['status'], hits=len(result['retrieval']['hits']), output=str(args.output_dir)), ensure_ascii=False))
        return 0 if result['status'] == 'success' else 2
    except Exception:
        print(json.dumps(dict(status='failed', error_code='lesson_retrieval_failed')))
        return 1


if __name__ == '__main__': raise SystemExit(main())
