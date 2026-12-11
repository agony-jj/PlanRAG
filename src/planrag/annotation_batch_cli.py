"""Batch annotation (API) or separate offline Document export."""
import argparse
from pathlib import Path

from planrag.config import Settings
from planrag.services.annotation_service import AnnotationService
from planrag.services.deepseek_chat import DeepSeekChatClient
from planrag.services.annotation_batch import run_annotation_batch, export_annotation_documents


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("annotate")
    run.add_argument("context_dir", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--force", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    convert = sub.add_parser("convert")
    convert.add_argument("batch_dir", type=Path)
    convert.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "annotate":
        if args.limit is not None and args.limit < 1:
            parser.error("limit must be positive")
        paths = sorted(args.context_dir.glob("*.context.json"))
        if not paths:
            parser.error("No context.json files found")
        if args.limit:
            paths = paths[:args.limit]
        result = run_annotation_batch(paths, args.output_dir,
            service=AnnotationService(DeepSeekChatClient(Settings(deepseek_max_retries=0))),
            force=args.force, retry_failed_only=args.retry_failed,
            progress=lambda e: print(f"{e['status']} cache={e['cache_hit']} {e['input']}", flush=True))
    else:
        result = export_annotation_documents(args.batch_dir, args.output_dir)
    print(f"successful={result['successful']} units={len(result['units'])}")
    return 0 if result["successful"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
