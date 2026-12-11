"""Manual online requirement extraction; does not retrieve or generate lessons."""
import argparse
import json
from pathlib import Path
from planrag.services.lesson_request import parse_lesson_request
from planrag.services.annotation_batch import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--accept-defaults', action='store_true')
    args = parser.parse_args(argv)
    result = parse_lesson_request(args.text, accept_defaults=args.accept_defaults)
    write_json(args.output, result.model_dump(mode='json'))
    print(json.dumps(dict(status=result.status, questions=result.questions, error_code=result.error_code,
                         output=str(args.output)), ensure_ascii=False))
    return {'ready': 0, 'needs_input': 2, 'failed': 1}[result.status]


if __name__ == '__main__': raise SystemExit(main())
