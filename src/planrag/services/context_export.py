"""Shared context assembly/export for the CLI and upload orchestration."""
from pathlib import Path
from planrag.schemas.context import ContextPolicy
from planrag.services.annotation_context import ContextBuildError, build_annotation_context
from planrag.services.annotation_batch import write_json


def export_resource_contexts(resource, parsed_json, output_dir, *, policy=None, unit_id=None):
    policy = policy or ContextPolicy()
    selected = [u for u in resource.units if unit_id is None or u.unit_id == unit_id]
    if not selected:
        raise ValueError('No matching units')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, unit in enumerate(selected):
        try:
            context = build_annotation_context(resource, unit.unit_id, parse_result_ref=parsed_json, policy=policy)
            stem = f'{index:04d}-{context.fingerprint[:16]}'
            write_json(output / f'{stem}.context.json', context.model_dump(mode='json'))
            (output / f'{stem}.input.json').write_text(context.to_model_json(), encoding='utf-8')
            entries.append(dict(unit_id=unit.unit_id, status='success', stem=stem,
                                fingerprint=context.fingerprint, input_chars=len(context.to_model_json()),
                                sources=len(context.sources), warnings=context.warnings))
        except ContextBuildError:
            entries.append(dict(unit_id=unit.unit_id, status='failed', error='context_build_failed'))
    summary = dict(real_api_calls=0, successful=all(e['status'] == 'success' for e in entries), units=entries)
    write_json(output / 'manifest.json', summary)
    return summary
