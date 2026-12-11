"""Optional OCR supplement for extracted DOCX image placements."""
from planrag.schemas.parsing import ImageLocation, ParseIssue, ParsedResource, StageResult
from .base import ParseError, stable_id
from .image_parser import ImageParser


def enrich_images(result, settings, client):
    refs = []
    ocr_issues = []
    for unit in result.units:
        unit_issues = []
        # Iterate original placement blocks only, not newly appended OCR blocks.
        placements = [b for b in unit.blocks if b.kind == "image"]
        for placement in placements:
            for aid in placement.content.asset_refs:
                asset = next(a for a in result.assets if a.asset_id == aid)
                try:
                    image_result = ImageParser(settings, client).parse(asset.path)
                except ParseError:
                    unit_issues.append(ParseIssue(code="docx_image_unsupported", message="该内嵌图片暂不能进入 OCR。",
                        stage="ocr", location=asset.location))
                    continue
                image_unit = image_result.units[0]
                source_id = image_result.assets[0].asset_id
                # OCR evidence stays image-local; displayed blocks retain the original DOCX placement.
                def rebind(fragment):
                    if isinstance(fragment.location, ImageLocation) and fragment.location.image_id == source_id:
                        fragment.location.image_id = aid
                for issue in image_result.issues:
                    issue.location = asset.location
                    unit_issues.append(issue)
                for block in image_unit.blocks:
                    block.block_id = stable_id(result.resource.resource_id,result.resource.resource_version,
                        "block",placement.block_id+":"+block.block_id)
                    block.parent_block_id = placement.block_id
                    block.order = len(unit.blocks)
                    block.location = asset.location
                    block.additional_locations = []
                    for fragment in block.content.fragments:
                        rebind(fragment)
                    for cell in block.cells:
                        cell.location = asset.location
                        for fragment in cell.content.fragments:
                            rebind(fragment)
                    unit.blocks.append(block)
                for fragment in image_unit.content.fragments:
                    rebind(fragment)
                unit.content.fragments.extend(image_unit.content.fragments)
                if image_unit.content.text:
                    unit.content.text += ("\n" if unit.content.text else "")+image_unit.content.text
                refs.extend(ref for stage in image_result.stages if stage.stage == "ocr" for ref in stage.artifact_refs)
        ocr_issues.extend(unit_issues)
        unit.issues.extend(unit_issues)
        if unit_issues:
            unit.status = "partial"
        unit.stages.append(StageResult(stage="ocr",status="partial" if unit_issues else "success" if placements else "skipped",
                                      issues=unit_issues))
    result.issues.extend(ocr_issues)
    result.stages = [s for s in result.stages if s.stage != "ocr"]
    result.stages.append(StageResult(stage="ocr",status="partial" if ocr_issues else "success" if result.assets else "skipped",
        issues=ocr_issues,artifact_refs=list(dict.fromkeys(refs))))
    if ocr_issues and result.status == "success":
        result.status = "partial"
    return ParsedResource.model_validate_json(result.model_dump_json())
