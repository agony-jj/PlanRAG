import argparse
import json
from pathlib import Path
from planrag.services.lesson_export import export_lesson_docx


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export validated lesson JSON to DOCX without API calls')
    parser.add_argument('--lesson', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export_lesson_docx(json.loads(args.lesson.read_text(encoding='utf-8-sig')),
                          json.loads(args.sources.read_text(encoding='utf-8-sig')), args.output)
        print(json.dumps(dict(status='success', output=str(args.output)), ensure_ascii=False)); return 0
    except Exception:
        print(json.dumps(dict(status='failed', error_code='export_failed'))); return 1


if __name__ == '__main__': raise SystemExit(main())
