"""Stage-four metadata screening contracts."""
from typing import Literal
from pydantic import Field, model_validator
from planrag.schemas.parsing import Schema
from planrag.schemas.annotation import Text, DocumentKnowledgeStructure, AnnotationMetadata
from planrag.schemas.annotation import TeachingDocumentMetadata, DocumentProvenance
from planrag.schemas.ingestion import RetrievalChunk

ScoreGroup = Literal['knowledge_labels', 'knowledge_structure', 'metadata']


class QueryMetadata(Schema):
    teaching_role: AnnotationMetadata.model_fields['teaching_role'].annotation = None
    teaching_method: AnnotationMetadata.model_fields['teaching_method'].annotation = None
    subject: Text | None = None
    grade: Text | None = None


class HardFilters(Schema):
    resource_id: Text | None = None
    subject: Text | None = None
    grade: Text | None = None
    resource_type: AnnotationMetadata.model_fields['resource_type'].annotation = None
    teaching_role: AnnotationMetadata.model_fields['teaching_role'].annotation = None
    teaching_method: AnnotationMetadata.model_fields['teaching_method'].annotation = None


class ScreeningQuery(Schema):
    knowledge_labels: list[Text] = Field(default_factory=list)
    knowledge_structure: DocumentKnowledgeStructure | None = None
    metadata: QueryMetadata = Field(default_factory=QueryMetadata)
    hard_filters: HardFilters = Field(default_factory=HardFilters)

    def embedding_metadata(self):
        data = self.model_dump(exclude={'hard_filters'})
        return data


class ScreeningWeights(Schema):
    knowledge_labels: float = Field(ge=0)
    knowledge_structure: float = Field(ge=0)
    metadata: float = Field(ge=0)

    @model_validator(mode='after')
    def nonzero(self):
        if sum(self.model_dump().values()) <= 0:
            raise ValueError('At least one weight must be positive')
        return self


class ScreeningPolicy(Schema):
    version: Literal['metadata-screening-1'] = 'metadata-screening-1'
    weights: ScreeningWeights = Field(default_factory=lambda: ScreeningWeights(
        knowledge_labels=0.5, knowledge_structure=0.3, metadata=0.2))
    metadata_top_k: int = Field(default=50, ge=1, strict=True)


class FieldSimilarity(Schema):
    cosine: float | None = Field(default=None, ge=-1, le=1)
    similarity: float = Field(ge=0, le=1)
    missing: bool

    @model_validator(mode='after')
    def consistent(self):
        if self.missing:
            if self.cosine is not None or self.similarity != 0:
                raise ValueError('Missing field must have no cosine and a zero score')
        elif self.cosine is None or abs(self.similarity - (self.cosine+1)/2) > 1e-8:
            raise ValueError('Similarity must be mapped from cosine')
        return self


class FieldContribution(FieldSimilarity):
    normalized_weight: float = Field(ge=0, le=1)
    contribution: float = Field(ge=0, le=1)


class ScreenedUnit(Schema):
    unit_id: str
    resource_id: str
    generation: str
    signature: str
    score: float = Field(ge=0, le=1)
    field_scores: dict[ScoreGroup, FieldContribution]


class ScreeningResult(Schema):
    policy: ScreeningPolicy
    active_groups: list[ScoreGroup]
    filtered_unit_count: int = Field(ge=0)
    evaluated_unit_count: int = Field(ge=0)
    incompatible_unit_count: int = Field(ge=0)
    units: list[ScreenedUnit]
    embedding_profile: dict
    text_template_version: Literal['metadata-text-2'] = 'metadata-text-2'


class DenseRerankPolicy(Schema):
    version: Literal['content-rerank-1'] = 'content-rerank-1'
    dense_top_k: int = Field(default=20, ge=1, strict=True)


class DenseQuery(Schema):
    semantic_query: Text
    screening_query: ScreeningQuery


class RankedChunk(RetrievalChunk):
    generation: Text
    signature: Text
    metadata: TeachingDocumentMetadata
    score: float = Field(ge=-1, le=1)
    screening_score: float = Field(ge=0, le=1)


class DenseRerankResult(Schema):
    policy: DenseRerankPolicy
    screening: ScreeningResult
    candidate_unit_count: int = Field(ge=0)
    candidate_chunk_count: int = Field(ge=0)
    chunks: list[RankedChunk]


class SelectionPolicy(Schema):
    version: Literal['dedup-mmr-1'] = 'dedup-mmr-1'
    final_top_k: int = Field(default=5, ge=1, strict=True)
    mmr_lambda: float = Field(default=0.7, ge=0, le=1)
    merge_overlapping_passages: bool = True


class MMRTrace(Schema):
    selection_rank: int = Field(ge=1)
    relevance: float = Field(ge=0, le=1)
    redundancy: float = Field(ge=0, le=1)
    mmr_score: float = Field(ge=-1, le=1)


class SelectedCandidate(Schema):
    representative: RankedChunk
    members: list[RankedChunk] = Field(min_length=1)
    mmr: MMRTrace


class ResultSource(Schema):
    chunk: RankedChunk
    provenance: DocumentProvenance | None = None
    location_status: Literal['resolved', 'id_only']


class RetrievalHit(Schema):
    evidence_id: Text
    chunk: RankedChunk
    mmr: MMRTrace
    sources: list[ResultSource] = Field(min_length=1)


class DisplayPassage(Schema):
    resource_id: Text
    unit_id: Text
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    page_content: str = Field(min_length=1)
    chunk_ids: list[Text]
    evidence_ids: list[Text]


class RetrievalResult(Schema):
    policy: SelectionPolicy
    reranking: DenseRerankResult
    deduplicated_candidate_count: int = Field(ge=0)
    removed_duplicate_count: int = Field(ge=0)
    unresolved_source_count: int = Field(ge=0)
    hits: list[RetrievalHit]
    display_passages: list[DisplayPassage]
