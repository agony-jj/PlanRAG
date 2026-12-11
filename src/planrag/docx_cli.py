"""Run with python -m planrag.docx_cli INPUT.docx --output RESULT.json."""
import argparse
from pathlib import Path

from planrag.parsers.base import ParseError
from planrag.parsers.docx_parser import DOCXParser


def main():
    cli = argparse.ArgumentParser(description="DOCX native extraction (no API key required)")
    cli.add_argument("input", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ocr", action="store_true", help="OCR embedded images using the shared client")
    args = cli.parse_args()
    try:
        result = DOCXParser().parse(args.input, include_ocr=args.ocr)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except (ParseError, OSError) as exc:
        cli.exit(2, f"DOCX extraction failed: {exc}\n")
    print(f"status={result.status} units={len(result.units)} assets={len(result.assets)} issues={len(result.issues)}")
    return 2 if result.status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
