"""Saved request/retrieval -> structured lesson JSON (no retrieval or DOCX export)."""
import argparse
import json
from pathlib import Path
from uuid import uuid4
from planrag.services.annotation_batch import write_json
from planrag.services.lesson_context import build_lesson_context
from planrag.services.lesson_generation import generate_lesson


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--retrieval', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-input-chars', type=int, default=60000)
    args = parser.parse_args(argv)
    record = dict(run_id=uuid4().hex, status='failed', stage='context', error_code=None)
    created = False
    try:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('output_directory_not_empty')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        created = True
        write_json(args.output_dir/'result.json', dict(record, status='running'))
        context = build_lesson_context(
            json.loads(args.request.read_text(encoding='utf-8-sig')),
            json.loads(args.retrieval.read_text(encoding='utf-8-sig')))
        write_json(args.output_dir/'context.json', context.model_dump(mode='json', exclude={'source_map'}))
        write_json(args.output_dir/'sources.json', context.source_map.model_dump(mode='json'))
        record['stage'] = 'generation'
        write_json(args.output_dir/'result.json', dict(record, status='running'))
        result = generate_lesson(context, max_input_chars=args.max_input_chars)
        record.update(result.model_dump(mode='json', exclude={'lesson'}))
        if result.status == 'success':
            record['stage'] = 'save'
            write_json(args.output_dir/'lesson.json', result.lesson.model_dump(mode='json'))
            record['stage'] = 'validation'
        write_json(args.output_dir/'result.json', record)
        print(json.dumps(dict(status=record['status'], stage=record['stage'], error_code=record['error_code'],
                              output=str(args.output_dir)), ensure_ascii=False))
        return 0 if result.status == 'success' else 1
    except KeyboardInterrupt:
        record.update(status='failed', error_code='interrupted')
        if created: write_json(args.output_dir/'result.json', record)
        print(json.dumps(dict(status='failed', error_code='interrupted')))
        return 130
    except Exception:
        record.update(status='failed', error_code='lesson_generation_failed')
        if created:
            try: write_json(args.output_dir/'result.json', record)
            except OSError: pass
        print(json.dumps(dict(status='failed', stage=record['stage'], error_code=record['error_code'])))
        return 1


if __name__ == '__main__': raise SystemExit(main())
