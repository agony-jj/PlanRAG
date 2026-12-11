"""Prepare generation context and prompts from saved retrieval artifacts (offline)."""
import argparse
import json
from pathlib import Path
from planrag.services.lesson_context import build_lesson_context
from planrag.services.lesson_prompts import build_lesson_messages, PROMPT_VERSION
from planrag.services.annotation_batch import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--retrieval', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-input-chars', type=int, default=60000)
    args = parser.parse_args(argv)
    try:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('output_directory_not_empty')
        context = build_lesson_context(
            json.loads(args.request.read_text(encoding='utf-8-sig')),
            json.loads(args.retrieval.read_text(encoding='utf-8-sig')))
        messages = build_lesson_messages(context, max_input_chars=args.max_input_chars)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir/'context.json', context.model_dump(mode='json', exclude={'source_map'}))
        write_json(args.output_dir/'sources.json', context.source_map.model_dump(mode='json'))
        write_json(args.output_dir/'messages.json', messages)
        summary = dict(status='success', prompt_version=PROMPT_VERSION,
                       materials=len(context.materials), input_chars=sum(len(m['content']) for m in messages),
                       real_api_calls=0)
        write_json(args.output_dir/'result.json', summary)
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except Exception:
        print(json.dumps(dict(status='failed', error_code='lesson_context_failed')))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
