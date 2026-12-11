"""Single-image teaching units with optional remote OCR and EXIF mapping."""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from planrag.schemas.parsing import (Asset, Content, ImageLocation, ParsedResource,
    ParsedUnit, StageResult, TeachingMetadata)
from planrag.services.dashscope_ocr import DashScopeOCRClient
from planrag.services.geometry import exif_to_original, map_box
from planrag.services.ocr_client import OCRTask
from .base import BaseParser, ParseError, stable_id


class ImageParser(BaseParser):
    format = "image"

    def __init__(self, settings=None, ocr_client=None, *, tasks: tuple[OCRTask, ...] = ("text_location",)):
        super().__init__(settings, ocr_client)
        if len(tasks) != len(set(tasks)) or any(t not in ("text", "text_location", "table", "formula") for t in tasks):
            raise ValueError("Invalid or repeated OCR tasks")
        self.tasks = tasks

    def parse(self, path: Path, *, resource_id=None, resource_version=1):
        info = self.prepare_resource(path, resource_id=resource_id, resource_version=resource_version)
        try:
            with Image.open(info.source_path) as source:
                if source.format not in ("PNG", "JPEG"):
                    raise ParseError("Only PNG and JPEG images are supported")
                width, height = source.size
                media_type = "image/png" if source.format == "PNG" else "image/jpeg"
                if width*height > self.settings.ocr_max_pixels:
                    raise ParseError("Image exceeds configured pixel limit; crop before parsing")
                source.load()
                affine = exif_to_original(source.getexif().get(274, 1), width, height)
                normalized = ImageOps.exif_transpose(source).convert("RGB")
                normalized.info.clear()
                buffer = BytesIO()
                normalized.save(buffer, "PNG")
            folder = self.settings.data_dir / "images" / info.sha256
            folder.mkdir(parents=True, exist_ok=True)
            original = folder / ("original" + info.source_path.suffix.lower())
            if not original.exists():
                original.write_bytes(info.source_path.read_bytes())
            prepared = folder / "ocr-input.png"
            if not prepared.exists():
                prepared.write_bytes(buffer.getvalue())
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ParseError("Cannot read image or save image artifacts") from None
        aid = stable_id(info.resource_id, info.resource_version, "asset", "original")
        loc = ImageLocation(image_id=aid)
        assets = [Asset(asset_id=aid, path=original.resolve(), media_type=media_type,
                        location=loc, width=width, height=height)]
        unit = ParsedUnit(unit_id=stable_id(info.resource_id, info.resource_version, "unit", "image"),
            resource_id=info.resource_id, resource_version=info.resource_version, order=0,
            location=loc, content=Content(asset_refs=[aid]), metadata=TeachingMetadata(resource_type="图片素材"))
        native = StageResult(stage="native", status="success", artifact_refs=[str(original.resolve()), str(prepared.resolve())])
        stages, issues, raw_refs = [native], [], []
        primary = None
        client = self.ocr_client if self.ocr_client is not None else DashScopeOCRClient(self.settings)
        for task in self.tasks:
            response = client.recognize(prepared, image_id=aid, task=task)
            response = response.model_copy(deep=True)
            if response.raw_response_ref:
                raw_refs.append(response.raw_response_ref)
            issues.extend(response.issues)
            for block in response.blocks:
                block.order = len(unit.blocks)
                # All returned coordinates refer to EXIF-normalized OCR input pixels.
                locations = [block.location, *block.additional_locations,
                    *(fragment.location for fragment in block.content.fragments),
                    *(cell.location for cell in block.cells),
                    *(fragment.location for cell in block.cells for fragment in cell.content.fragments)]
                seen = set()
                for location in locations:
                    if id(location) in seen:
                        continue
                    seen.add(id(location))
                    if not isinstance(location, ImageLocation) or location.image_id != aid:
                        raise ParseError("OCR client returned an unrelated location")
                    location.bounding_boxes = [map_box(box, affine, width, height) for box in location.bounding_boxes]
                unit.blocks.append(block)
            if primary is None and response.status in ("success", "partial"):
                # Additional task representations remain in blocks; do not repeat them in body text.
                primary = response.blocks
        for block in primary or []:
            text = "\n".join(cell.content.text for cell in block.cells) if block.cells else block.content.text
            if text:
                unit.content.text += ("\n" if unit.content.text else "") + text
            unit.content.fragments.extend(block.content.fragments)
        # Empty successful OCR is valid for a text-free teaching image.
        ocr_status = "skipped" if not self.tasks else "partial" if issues and primary is not None else "failed" if issues else "success"
        stages.append(StageResult(stage="ocr", status=ocr_status, issues=issues, artifact_refs=list(dict.fromkeys(raw_refs))))
        status = "partial" if issues else "success"
        unit.status, unit.issues, unit.stages = status, issues, stages
        result = ParsedResource(resource=info, parser_version="image-0.3.0", units=[unit], assets=assets,
            status=status, issues=issues, stages=stages)
        return ParsedResource.model_validate_json(result.model_dump_json())
