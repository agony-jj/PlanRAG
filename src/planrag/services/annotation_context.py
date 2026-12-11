"""Deterministic context assembly from validated parse outputs; no model calls."""

import json
from hashlib import sha256
from pathlib import Path

from planrag.schemas.annotation import DocumentSource, EvidenceSource
from planrag.schemas.context import AnnotationContext, ContextPolicy, ContextSource, KnownMetadataValue
from planrag.schemas.parsing import Content, ParsedResource


class ContextBuildError(ValueError):
    pass


def build_annotation_context(resource: ParsedResource, unit_id: str, *,
                             parse_result_ref: str | Path,
                             policy: ContextPolicy | None = None) -> AnnotationContext:
    # Deep validation also protects against modified Pydantic instances.
    resource = ParsedResource.model_validate_json(resource.model_dump_json())
    policy = ContextPolicy.model_validate((policy or ContextPolicy()).model_dump())
    unit = next((u for u in resource.units if u.unit_id == unit_id), None)
    if unit is None:
        raise ContextBuildError("Unknown target unit_id")
    if unit.status not in ("success", "partial"):
        raise ContextBuildError("Target unit is not ready for annotation")
    if not unit.content.text.strip():
        raise ContextBuildError("Target has no readable text; complete extraction first")
    if len(unit.content.text) > policy.max_target_chars:
        raise ContextBuildError("Target exceeds max_target_chars; split the teaching unit explicitly")
    sources, warnings, omitted = [], [], []
    if unit.status == "partial" or unit.issues:
        warnings.append("target_parse_partial")
    if getattr(unit.location, "slide_hidden", False):
        warnings.append("target_slide_hidden")
    warnings.extend(f"parse_issue:{i.code}" for i in unit.issues)

    def add(text, *, owner=unit, scope="target", role="body", kind="unknown", trust="extracted",
            origin, location=None, block_id=None, fragment_location=None, **extra):
        if not text.strip():
            return None
        identity = [resource.resource.resource_id, resource.resource.resource_version, owner.unit_id,
                    scope, role, origin, text, kind,
                    location.model_dump(mode="json") if location else None]
        sid = "ctx_" + sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:32]
        item = ContextSource(source_id=sid, text=text, kind=kind, unit_id=owner.unit_id,
            scope=scope, role=role, trust=trust, can_cite=scope != "neighbor", origin=origin,
            location=location or owner.location, block_id=block_id, fragment_location=fragment_location, **extra)
        if all(s.source_id != sid for s in sources):
            sources.append(item)
        return sid

    def content_sources(content, *, owner, role, origin, location, block_id=None, scope="target", **extra):
        # Use fragments to preserve native/OCR/description boundaries. If fragment
        # coverage is incomplete, retain the selected text with unknown provenance.
        fragments = [f for f in content.fragments if f.text.strip() and f.text in content.text]
        for index, fragment in enumerate(fragments):
            add(fragment.text, owner=owner, role=role, scope=scope,
                origin=f"{origin}/fragment/{index}", kind=fragment.provenance.method,
                trust="candidate" if fragment.provenance.method == "generated_description" else "extracted",
                location=location, fragment_location=fragment.location, block_id=block_id, **extra)
        remainder = content.text
        for fragment in sorted(fragments, key=lambda f: len(f.text), reverse=True):
            remainder = remainder.replace(fragment.text, "", 1)
        if remainder.strip():
            add(content.text, owner=owner, role=role, scope=scope, origin=origin + "/selected_text",
                trust="unknown", location=location, block_id=block_id, **extra)
            warnings.append("text_provenance_incomplete")

    blocks = {b.block_id: b for b in unit.blocks}
    def covered_by_table(block):
        parent = block.parent_block_id
        while parent:
            ancestor = blocks[parent]
            if ancestor.cells:
                return True
            parent = ancestor.parent_block_id
        return False

    for block in sorted(unit.blocks, key=lambda b: b.order):
        if block.kind in ("comment", "revision") or block.status == "failed" or covered_by_table(block):
            continue
        role = "notes" if block.kind == "notes" else "heading" if block.kind == "heading" else "body"
        scope = "unit_context" if role == "notes" else "target"
        if block.cells:
            for cell in sorted(block.cells, key=lambda c: (c.row_index, c.column_index)):
                content_sources(cell.content, owner=unit, role="table_header" if cell.is_header else "table_cell",
                    origin=f"block/{block.block_id}/cell/{cell.row_index}/{cell.column_index}", location=cell.location,
                    block_id=block.block_id, table_id=block.block_id, row_index=cell.row_index,
                    column_index=cell.column_index, row_span=cell.row_span, column_span=cell.column_span)
        else:
            content_sources(block.content, owner=unit, role=role, scope=scope,
                            origin=f"block/{block.block_id}", location=block.location, block_id=block.block_id)
    if not any(s.scope == "target" for s in sources):
        content_sources(unit.content, owner=unit, role="body", origin="unit/content", location=unit.location)
    # The complete selected text is sent as target even when block evidence is
    # incomplete. Do not manufacture a native origin for uncovered text.
    target_texts = [s.text for s in sources if s.scope == "target"]
    remainder = unit.content.text
    for text in sorted(target_texts, key=len, reverse=True):
        remainder = remainder.replace(text, "")
    if remainder.strip():
        add(unit.content.text, origin="unit/unmapped_content", location=unit.location, trust="unknown")
        warnings.append("target_text_not_fully_mapped")

    for index, heading in enumerate(getattr(unit.location, "heading_path", [])):
        add(heading, scope="unit_context", role="heading", origin=f"unit/heading_path/{index}", trust="candidate")
    if unit.metadata.title:
        add(unit.metadata.title, scope="unit_context", role="title", origin="unit/title",
            trust="candidate" if unit.metadata.title_source == "layout_candidate" else "extracted")
    if resource.resource.metadata.title:
        add(resource.resource.metadata.title, scope="resource", role="title", origin="resource/title",
            trust="candidate")
    if unit.content.context.strip() and not any(s.role == "notes" for s in sources):
        add(unit.content.context, scope="unit_context", role="context", origin="unit/context", trust="unknown")

    known = {}
    for field in ("subject", "grade", "resource_type", "teaching_role", "teaching_method"):
        candidates = []
        for meta, level, owner in [(resource.resource.metadata, "resource", unit), (unit.metadata, "unit", unit)]:
            if level == "resource" and field in ("teaching_role", "teaching_method"):
                continue  # Local instructional intent does not inherit globally.
            value = getattr(meta, field)
            if value is None:
                continue
            for i, evidence in enumerate(meta.evidence):
                if (evidence.field not in (field, f"metadata.{field}") or evidence.source not in ("document", "user")
                        or value not in evidence.text or
                        (evidence.location is not None and evidence.location.format != resource.resource.format)):
                    continue
                candidates.append((value, level, evidence, i))
            if not any(c[1] == level for c in candidates):
                warnings.append(f"untrusted_metadata_ignored:{level}.{field}")
        values = {c[0] for c in candidates}
        if len(values) > 1:
            warnings.append(f"metadata_conflict:{field}")
            continue  # Never silently pick one conflicting restrictive value.
        if candidates:
            ids = []
            for value, level, evidence, index in candidates:
                ids.append(add(evidence.text, scope="resource" if level == "resource" else "unit_context",
                    role="metadata", kind="trusted_metadata", trust="trusted", metadata_field=field,
                    location=evidence.location or unit.location, origin=f"metadata/{level}/{field}/{index}"))
            known[field] = KnownMetadataValue(value=candidates[-1][0], source_ids=ids,
                scope="unit" if any(c[1] == "unit" for c in candidates) else "resource")

    if policy.neighbor_window:
        ordered = sorted(resource.units, key=lambda u: u.order)
        index = next(i for i, u in enumerate(ordered) if u.unit_id == unit_id)
        for other in ordered[max(0, index - 1): index + 2]:
            if other.unit_id != unit_id and other.status in ("success", "partial"):
                content_sources(other.content, owner=other, role="body", scope="neighbor",
                                origin="neighbor/content", location=other.location)

    def assemble():
        base = resource.resource
        document_source = DocumentSource(resource_id=base.resource_id, resource_version=base.resource_version,
            unit_id=unit_id, source_path=str(base.source_path), source_format=base.format, source_sha256=base.sha256,
            location=unit.location, additional_locations=unit.additional_locations,
            title=unit.metadata.title, context=unit.content.context, parse_result_ref=str(parse_result_ref),
            asset_refs=list(dict.fromkeys([*unit.content.asset_refs,
                *(ref for block in unit.blocks for ref in block.content.asset_refs)])),
            evidence_sources=[EvidenceSource.model_validate(s.model_dump(include=set(EvidenceSource.model_fields))) for s in sources])
        return AnnotationContext(resource_id=base.resource_id, resource_version=base.resource_version,
            parser_version=resource.parser_version,
            unit_id=unit_id, page_content=unit.content.text, sources=sources, known_metadata=known,
            document_source=document_source, warnings=list(dict.fromkeys(warnings)),
            omitted_source_ids=omitted, policy=policy)

    while True:
        context = assemble()
        if len(context.to_model_json()) <= policy.max_input_chars:
            return context
        protected = {sid for value in known.values() for sid in value.source_ids}
        removable = [s for s in sources if s.scope != "target" and s.source_id not in protected]
        if not removable:
            raise ContextBuildError("Required context exceeds max_input_chars; split target or raise input budget")
        # Neighbors first, then generic context, then notes/headings/titles.
        victim = max(removable, key=lambda s: (s.scope == "neighbor", s.role == "context", sources.index(s)))
        sources.remove(victim)
        omitted.append(victim.source_id)
        warnings.append("optional_context_omitted")
