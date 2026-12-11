"""python -m planrag.image_cli IMAGE --output RESULT.json [--no-ocr]."""
import argparse
from pathlib import Path

from planrag.parsers import ImageParser, ParseError


def main():
    cli = argparse.ArgumentParser(description="Image extraction and remote OCR")
    cli.add_argument("input", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--task", action="append", choices=("text", "text_location", "table", "formula"))
    cli.add_argument("--no-ocr", action="store_true")
    args = cli.parse_args()
    if args.no_ocr and args.task:
        cli.error("--no-ocr cannot be combined with --task")
    if args.task and len(args.task) != len(set(args.task)):
        cli.error("OCR tasks must not repeat")
    try:
        result = ImageParser(tasks=() if args.no_ocr else tuple(args.task or ["text_location"])).parse(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except (ParseError, OSError):
        cli.exit(2, "Image extraction failed; check input format and data directory.\n")
    print(f"status={result.status} units={len(result.units)} assets={len(result.assets)} issues={len(result.issues)}")
    return 0 if result.status == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
