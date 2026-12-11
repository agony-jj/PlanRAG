"""Manual single-unit online annotation; produces no Document."""
import argparse
from pathlib import Path

from planrag.config import Settings
from planrag.schemas.context import AnnotationContext
from planrag.services.annotation_service import AnnotationOptions, AnnotationService
from planrag.services.deepseek_chat import DeepSeekChatClient


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context_json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-page-content", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args(argv)
    context = AnnotationContext.model_validate_json(args.context_json.read_text(encoding="utf-8"))
    if args.output.resolve() == args.context_json.resolve():
        parser.error("Output must differ from the input context")
    service = AnnotationService(DeepSeekChatClient(Settings(deepseek_max_retries=0)), options=AnnotationOptions(
        include_page_content=args.include_page_content, max_repairs=0 if args.no_repair else 1))
    print("Annotating one unit: thinking enabled/high by default; up to two model calls.", flush=True)
    result = service.run(context)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(f"status={result.status}; error={result.error_code}; output={args.output}")
    return 0 if result.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
