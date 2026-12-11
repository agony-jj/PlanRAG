"""python -m planrag.pdf_cli INPUT.pdf --output RESULT.json [--no-ocr]."""
import argparse
from pathlib import Path
from planrag.parsers import PDFParser, ParseError


def main():
    cli=argparse.ArgumentParser(description="PDF native extraction and optional OCR")
    cli.add_argument("input",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--no-ocr",action="store_true")
    args=cli.parse_args()
    try:
        result=PDFParser().parse(args.input,include_ocr=not args.no_ocr)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2),encoding="utf-8")
    except (ParseError,OSError):
        cli.exit(2,"PDF extraction failed; check the input file and output directory.\n")
    print(f"status={result.status} pages={len(result.pages)} units={len(result.units)} assets={len(result.assets)} issues={len(result.issues)}")
    return 0 if result.status=="success" else 2


if __name__=="__main__":
    raise SystemExit(main())
