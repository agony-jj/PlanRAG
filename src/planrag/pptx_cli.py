"""PPTX to initial slide units, optional rendering and page OCR."""
import argparse
from pathlib import Path
from planrag.parsers import PPTXParser,ParseError


def main():
    cli=argparse.ArgumentParser(description="PPTX native extraction, rendering and OCR")
    cli.add_argument("input",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--native-only",action="store_true")
    cli.add_argument("--no-ocr",action="store_true")
    args=cli.parse_args()
    try:
        result=PPTXParser().parse(args.input,include_render=not args.native_only,include_ocr=not(args.native_only or args.no_ocr))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2),encoding="utf-8")
    except (ParseError,OSError):
        cli.exit(2,"PPTX extraction failed; check input file and output directory.\n")
    print(f"status={result.status} slides={len(result.units)} assets={len(result.assets)} issues={len(result.issues)}")
    return 0 if result.status=="success" else 2


if __name__=="__main__":
    raise SystemExit(main())
