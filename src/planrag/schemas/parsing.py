"""Stage-one extraction contracts; blocks are NOT final retrieval chunks.

Page/slide numbers are one-based. Paragraph/table/row/column/order are zero-based.
All geometric locations use a top-left origin with x rightwards and y downwards.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ID = Annotated[str, Field(min_length=1)]
Index = Annotated[int, Field(ge=0, strict=True)]
Number = Annotated[int, Field(ge=1, strict=True)]
Format = Literal["docx", "pptx", "pdf", "image"]
Status = Literal["pending", "success", "partial", "failed", "skipped"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class BoundingBox(Schema):
    x0: float = Field(ge=0)
    y0: float = Field(ge=0)
    x1: float = Field(gt=0)
    y1: float = Field(gt=0)
    space: Literal["pixel", "point", "emu", "normalized"]
    canvas_width: float = Field(gt=0)
    canvas_height: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if not (self.x0 < self.x1 <= self.canvas_width
                and self.y0 < self.y1 <= self.canvas_height):
            raise ValueError("Bounding box must lie within its canvas")
        if self.space == "normalized" and (self.canvas_width, self.canvas_height) != (1, 1):
            raise ValueError("Normalized coordinates use a 1 x 1 canvas")
        return self


class DocxLocation(Schema):
    format: Literal["docx"] = "docx"
    part: str = "word/document.xml"
    heading_path: list[str] = Field(default_factory=list)
    # XML path also supports nested tables and comment/revision anchoring.
    xml_path: ID
    paragraph_index: Index | None = None
    table_index: Index | None = None
    row_index: Index | None = None
    column_index: Index | None = None

    @model_validator(mode="after")
    def validate_cell(self) -> Self:
        if self.row_index is not None and self.table_index is None:
            raise ValueError("A table row requires table_index")
        if self.column_index is not None and self.row_index is None:
            raise ValueError("A table column requires row_index")
        return self


class PPTXLocation(Schema):
    format: Literal["pptx"] = "pptx"
    slide_number: Number
    shape_id: str | None = None
    xml_path: str | None = None
    package_part: str | None = None
    slide_hidden: bool | None = None
    part: Literal["slide", "notes"] = "slide"
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)


class PDFLocation(Schema):
    format: Literal["pdf"] = "pdf"
    page_number: Number
    heading_path: list[str] = Field(default_factory=list)
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)


class ImageLocation(Schema):
    format: Literal["image"] = "image"
    image_id: ID
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)


Location = Annotated[DocxLocation | PPTXLocation | PDFLocation | ImageLocation,
                     Field(discriminator="format")]


class ParseIssue(Schema):
    code: ID
    message: ID  # Sanitized user-facing message, never raw HTTP headers/errors.
    stage: Literal["input", "native", "render", "ocr", "structure", "validation"]
    severity: Literal["warning", "error"] = "error"
    retryable: bool = False
    location: Location | None = None


class StageResult(Schema):
    stage: Literal["native", "render", "ocr", "structure"]
    status: Status = "pending"
    issues: list[ParseIssue] = Field(default_factory=list)
    artifact_refs: list[str] = Field(default_factory=list)


class Provenance(Schema):
    method: Literal["native", "ocr", "generated_description"]
    engine: ID
    model: str | None = None
    model_version: str | None = None
    task: str | None = None
    raw_response_ref: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)


class TextFragment(Schema):
    text: str
    provenance: Provenance
    location: Location


class Content(Schema):
    # Selected readable extraction text; fragments preserve the underlying evidence.
    text: str = ""
    context: str = ""
    fragments: list[TextFragment] = Field(default_factory=list)
    asset_refs: list[ID] = Field(default_factory=list)


class MetadataEvidence(Schema):
    field: ID
    text: ID
    source: Literal["document", "user", "model"]
    location: Location | None = None


class TeachingMetadata(Schema):
    title: str | None = None
    title_source: Literal["placeholder", "layout_candidate", "document_heading"] | None = None
    subject: str | None = None
    grade: str | None = None
    resource_type: Literal["教案", "课件", "教材", "练习", "图片素材", "其他"] | None = None
    teaching_role: Literal["课堂导入", "概念讲解", "实验探究", "例题分析", "练习", "总结", "评价", "其他"] | None = None
    teaching_method: Literal["问题导入", "案例导入", "实验演示", "讨论", "讲解", "其他"] | None = None
    knowledge_ids: list[ID] = Field(default_factory=list)
    evidence: list[MetadataEvidence] = Field(default_factory=list)


class TableCell(Schema):
    row_index: Index
    column_index: Index
    row_span: Number = 1
    column_span: Number = 1
    is_header: bool = False
    content: Content = Field(default_factory=Content)
    location: Location


class TextStyle(Schema):
    font_name: str | None = None
    font_size: float | None = Field(default=None, gt=0)
    bold: bool | None = None
    italic: bool | None = None
    color: str | None = None


class ChartSeries(Schema):
    name: str | None = None
    values: list[float | None] = Field(default_factory=list)
    x_values: list[float | None] = Field(default_factory=list)


class ChartData(Schema):
    chart_type: str
    title: str | None = None
    categories: list[str] = Field(default_factory=list)
    series: list[ChartSeries] = Field(default_factory=list)


class ParsedBlock(Schema):
    block_id: ID
    order: Index
    parent_block_id: ID | None = None
    kind: Literal["heading", "paragraph", "list", "table", "image", "chart",
                  "formula", "notes", "comment", "revision", "group", "shape"]
    content: Content = Field(default_factory=Content)
    location: Location
    additional_locations: list[Location] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    heading_level: Number | None = None
    style: TextStyle | None = None
    chart: ChartData | None = None
    shape_name: str | None = None
    z_order: Index | None = None
    list_level: Index | None = None
    list_marker: str | None = None
    list_id: str | None = None
    list_format: str | None = None
    annotation_id: str | None = None
    author: str | None = None
    semantic_role: Literal["question_stem", "option", "answer", "explanation", "figure_caption"] | None = None
    revision_type: Literal["insert", "delete"] | None = None
    status: Status = "pending"
    issues: list[ParseIssue] = Field(default_factory=list)


class Asset(Schema):
    asset_id: ID
    path: Path
    media_type: ID
    location: Location  # Placement in the original resource, not just the crop.
    width: Number | None = None
    height: Number | None = None
    # Maps asset pixel (x,y) to original-source coordinates: a*x+c*y+e,b*x+d*y+f.
    to_source_affine: tuple[float, float, float, float, float, float] | None = None


class ParsedUnit(Schema):
    unit_id: ID
    resource_id: ID
    resource_version: Number
    order: Index
    unit_type: Literal["section", "question", "page", "image", "slide"] | None = None
    content: Content = Field(default_factory=Content)
    location: Location
    additional_locations: list[Location] = Field(default_factory=list)
    metadata: TeachingMetadata = Field(default_factory=TeachingMetadata)
    blocks: list[ParsedBlock] = Field(default_factory=list)
    status: Status = "pending"
    stages: list[StageResult] = Field(default_factory=list)
    issues: list[ParseIssue] = Field(default_factory=list)


class UnitRelation(Schema):
    from_unit_id: ID
    to_unit_id: ID
    relation: Literal["next_step", "related"]
    evidence: ID


class ResourceInfo(Schema):
    resource_id: ID
    resource_version: Number = 1
    source_path: Path
    format: Format
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    metadata: TeachingMetadata = Field(default_factory=TeachingMetadata)


class PDFPageInfo(Schema):
    page_number: Number
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    rotation: Literal[0, 90, 180, 270] = 0
    cropbox: tuple[float, float, float, float] | None = None
    page_type: Literal["native", "scanned", "mixed", "vector", "blank", "unknown"]
    native_text_chars: Index
    ocr_regions: list[BoundingBox] = Field(default_factory=list)


class ParsedResource(Schema):
    schema_version: Literal["1.0"] = "1.0"
    resource: ResourceInfo
    parser_version: ID
    units: list[ParsedUnit] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    relations: list[UnitRelation] = Field(default_factory=list)
    pages: list[PDFPageInfo] = Field(default_factory=list)
    status: Status = "pending"
    stages: list[StageResult] = Field(default_factory=list)
    issues: list[ParseIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        def unique(values, label):
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label}")
            return set(values)

        unit_ids = unique([u.unit_id for u in self.units], "unit_id")
        asset_ids = unique([a.asset_id for a in self.assets], "asset_id")
        unique([u.order for u in self.units], "unit order")
        blocks = [b for u in self.units for b in u.blocks]
        unique([b.block_id for b in blocks], "block_id")
        if self.status == "success" and (not self.units or any(u.status != "success" for u in self.units)):
            raise ValueError("Successful resource requires successful units")
        if self.status == "success" and any(s.status not in ("success", "skipped") for s in self.stages):
            raise ValueError("Successful resource cannot have incomplete stages")
        contents = []
        for unit in self.units:
            if (unit.resource_id, unit.resource_version) != (self.resource.resource_id, self.resource.resource_version):
                raise ValueError("Unit belongs to a different resource/version")
            if any(loc.format != self.resource.format for loc in [unit.location, *unit.additional_locations]):
                raise ValueError("Unit location format differs from resource format")
            unique([b.order for b in unit.blocks], "block order")
            if unit.status == "success" and any(b.status != "success" for b in unit.blocks):
                raise ValueError("Successful unit cannot have incomplete blocks")
            if unit.status == "success" and any(s.status not in ("success", "skipped") for s in unit.stages):
                raise ValueError("Successful unit cannot have incomplete stages")
            parents = {b.block_id: b.parent_block_id for b in unit.blocks}
            for block in unit.blocks:
                if any(loc.format != self.resource.format for loc in [block.location, *block.additional_locations]):
                    raise ValueError("Block location must refer to original resource")
                unique([(c.row_index, c.column_index) for c in block.cells], "table cell anchor")
                visited = {block.block_id}
                parent = block.parent_block_id
                while parent is not None:
                    if parent not in parents or parent in visited:
                        raise ValueError("Block parent must be local and acyclic")
                    visited.add(parent)
                    parent = parents[parent]
                contents.extend([block.content, *(c.content for c in block.cells)])
            contents.append(unit.content)
        for content in contents:
            if not set(content.asset_refs) <= asset_ids:
                raise ValueError("Unknown asset reference")
            for fragment in content.fragments:
                if isinstance(fragment.location, ImageLocation) and fragment.location.image_id not in asset_ids:
                    raise ValueError("Unknown image fragment reference")
        for rel in self.relations:
            if rel.from_unit_id not in unit_ids or rel.to_unit_id not in unit_ids:
                raise ValueError("Unknown unit relation endpoint")
            if rel.from_unit_id == rel.to_unit_id:
                raise ValueError("Self unit relation is not allowed")
        return self
