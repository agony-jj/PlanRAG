"""Grouped teaching annotations and evidence-free LangChain Documents.

Annotation evidence is validated before projection, then omitted from Document.
Document round trips preserve stored data, not the original annotation evidence.
"""

from typing import Annotated, Literal, Self

from langchain_core.documents import Document
from pydantic import Field, StringConstraints, model_validator

from planrag.schemas.parsing import Format, Location, Number, Schema

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TagField = Literal["knowledge_labels", "metadata.teaching_role", "metadata.teaching_method",
                   "metadata.subject", "metadata.grade", "metadata.resource_type"]


class AnnotationEvidence(Schema):
    evidence_id: Text
    # References a program-built context item; never a model-invented filepath.
    source_id: Text
    quote: Text
    field: TagField | Literal["knowledge_structure"]
    value: Text


OrganizationPattern = Literal["直接陈述", "并列展开", "对比辨析", "递进展开", "问题驱动",
                              "情境引入", "总分组织", "步骤流程", "例证说明", "归纳总结"]


class DocumentKnowledgeStructure(Schema):
    organization_patterns: list[OrganizationPattern]
    description: Text | None
    outline: list[Text]

    @model_validator(mode="after")
    def check_organization(self):
        if len(self.organization_patterns) != len(set(self.organization_patterns)):
            raise ValueError("Duplicate organization pattern")
        if (self.organization_patterns or self.outline) and self.description is None:
            raise ValueError("Nonempty organization requires a description")
        return self


class KnowledgeStructure(DocumentKnowledgeStructure):
    evidence_ids: list[Text]

    @model_validator(mode="after")
    def check_structure_evidence(self):
        populated = bool(self.organization_patterns or self.description or self.outline)
        if populated != bool(self.evidence_ids):
            raise ValueError("Organization content and evidence must be present together")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Duplicate structure evidence ID")
        return self


def validate_knowledge_structure(labels, structure):
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate knowledge label")


class AnnotationMetadata(Schema):
    teaching_role: Literal["课堂导入", "概念讲解", "实验探究", "例题分析", "练习", "总结", "评价", "其他"] | None
    teaching_method: Literal["问题导入", "案例导入", "实验演示", "讨论", "讲解", "其他"] | None
    subject: Text | None
    grade: Text | None
    resource_type: Literal["教案", "课件", "教材", "练习", "图片素材", "其他"] | None


class TeachingAnnotation(Schema):
    knowledge_labels: list[Text]
    knowledge_structure: KnowledgeStructure
    metadata: AnnotationMetadata
    evidence: list[AnnotationEvidence]

    def annotation_value(self, field: str):
        if field == "knowledge_labels":
            return self.knowledge_labels
        return getattr(self.metadata, field.removeprefix("metadata."))

    @model_validator(mode="after")
    def validate_evidence_links(self) -> Self:
        validate_knowledge_structure(self.knowledge_labels, self.knowledge_structure)
        ids = [e.evidence_id for e in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evidence ID")
        facts = {(e.field, e.value) for e in self.evidence}
        for field in ("knowledge_labels", "metadata.teaching_role", "metadata.teaching_method",
                      "metadata.subject", "metadata.grade", "metadata.resource_type"):
            value = self.annotation_value(field)
            values = value if isinstance(value, list) else ([] if value is None else [value])
            for item in values:
                if (field, item) not in facts:
                    raise ValueError(f"Missing evidence for {field}: {item}")
        for evidence in self.evidence:
            if evidence.field != "knowledge_structure":
                value = self.annotation_value(evidence.field)
                if evidence.value not in (value if isinstance(value, list) else [value]):
                    raise ValueError("Evidence does not match an annotated value")
        structure_ids = {e.evidence_id for e in self.evidence if e.field == "knowledge_structure"}
        if set(self.knowledge_structure.evidence_ids) != structure_ids:
            raise ValueError("Structure evidence must reference exactly its knowledge_structure evidence")
        return self


class AnnotationPayload(TeachingAnnotation):
    # Intentionally do not strip or rewrite the selected extraction text.
    page_content: str = Field(min_length=1)

    @model_validator(mode="after")
    def meaningful_content(self) -> Self:
        if not self.page_content.strip():
            raise ValueError("page_content must contain readable text")
        return self


class EvidenceSource(Schema):
    source_id: Text
    kind: Literal["native", "ocr", "generated_description", "trusted_metadata", "unknown"]
    text: str
    location: Location | None = None
    block_id: Text | None = None


class AnnotationTrace(Schema):
    # Contract validity is separate from semantic acceptance.
    review_status: Literal["pending", "accepted", "needs_review"] = "pending"
    requested_model: Text | None = None
    response_model: Text | None = None
    prompt_version: Text | None = None
    raw_response_ref: Text | None = None


class KnowledgeBinding(Schema):
    label: Text
    status: Literal["pending", "confirmed"] = "pending"
    knowledge_id: Text | None = None

    @model_validator(mode="after")
    def confirmed_id(self) -> Self:
        if (self.status == "confirmed") != (self.knowledge_id is not None):
            raise ValueError("Only confirmed bindings have a knowledge_id")
        return self


class DocumentProvenance(Schema):
    resource_id: Text
    resource_version: Number
    unit_id: Text
    source_path: Text
    source_format: Format
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    location: Location
    additional_locations: list[Location] = Field(default_factory=list)
    title: Text | None = None
    context: str = ""
    asset_refs: list[Text] = Field(default_factory=list)
    parse_result_ref: Text

    @model_validator(mode="after")
    def check_sources(self) -> Self:
        locations = [self.location, *self.additional_locations]
        if any(loc.format != self.source_format for loc in locations):
            raise ValueError("Location format differs from source format")
        return self


class DocumentSource(DocumentProvenance):
    """Transient application context, including evidence used before projection."""

    evidence_sources: list[EvidenceSource]

    @model_validator(mode="after")
    def check_evidence_sources(self) -> Self:
        if any(s.location is not None and s.location.format != self.source_format
               for s in self.evidence_sources):
            raise ValueError("Evidence source location format differs from source format")
        ids = [s.source_id for s in self.evidence_sources]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evidence source ID")
        return self


class TeachingDocumentMetadata(AnnotationMetadata):
    """Minimal retrieval metadata; provenance/trace live in separate records."""
    resource_id: Text
    unit_id: Text
    knowledge_labels: list[Text]
    knowledge_structure: DocumentKnowledgeStructure

    @model_validator(mode="after")
    def check_knowledge(self) -> Self:
        validate_knowledge_structure(self.knowledge_labels, self.knowledge_structure)
        return self


class TeachingDocument(Schema):
    page_content: str = Field(min_length=1)
    metadata: TeachingDocumentMetadata

    @model_validator(mode="after")
    def readable_content(self) -> Self:
        if not self.page_content.strip():
            raise ValueError("page_content must contain readable text")
        return self

    @classmethod
    def from_annotation(cls, annotation: AnnotationPayload, source: DocumentSource,
                        *, original_content: str) -> Self:
        if annotation.page_content != original_content:
            raise ValueError("Annotation must preserve the selected original page_content")
        sources = {s.source_id: s.text for s in source.evidence_sources}
        for evidence in annotation.evidence:
            if evidence.source_id not in sources or evidence.quote not in sources[evidence.source_id]:
                raise ValueError("Evidence quote must occur in its referenced source")
        structure = annotation.knowledge_structure.model_dump(exclude={"evidence_ids"})
        metadata = TeachingDocumentMetadata(
            **annotation.metadata.model_dump(), resource_id=source.resource_id, unit_id=source.unit_id,
            knowledge_labels=annotation.knowledge_labels, knowledge_structure=structure,
        )
        return cls(page_content=original_content, metadata=metadata)

    def to_document(self) -> Document:
        return Document(page_content=self.page_content, metadata=self.metadata.model_dump(mode="json"))

    @classmethod
    def from_document(cls, document: Document) -> Self:
        return cls(page_content=document.page_content, metadata=document.metadata)
