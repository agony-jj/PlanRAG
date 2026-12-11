"""Assemble annotation contexts from parse JSON; does not call any API."""

import argparse
import json
from pathlib import Path

from planrag.schemas.context import ContextPolicy
from planrag.schemas.parsing import ParsedResource
from planrag.services.context_export import export_resource_contexts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parsed_json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unit-id")
    parser.add_argument("--neighbor-window", type=int, default=0, choices=(0, 1))
    parser.add_argument("--max-target-chars", type=int, default=20000)
    parser.add_argument("--max-input-chars", type=int, default=80000)
    args = parser.parse_args(argv)
    resource = ParsedResource.model_validate_json(args.parsed_json.read_text(encoding="utf-8"))
    policy = ContextPolicy(max_target_chars=args.max_target_chars, max_input_chars=args.max_input_chars,
                           neighbor_window=args.neighbor_window)
    selected = [u for u in resource.units if args.unit_id is None or u.unit_id == args.unit_id]
    if not selected:
        parser.error("Unknown unit_id")
    summary = export_resource_contexts(resource, args.parsed_json, args.output_dir, policy=policy, unit_id=args.unit_id)
    print(json.dumps({"units": len(summary['units']), "successful": summary["successful"], "real_api_calls": 0}))
    return 0 if summary["successful"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
