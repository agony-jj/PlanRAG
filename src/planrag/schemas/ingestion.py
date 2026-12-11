"""Contracts for unit metadata embeddings and content-only retrieval chunks."""
from typing import Literal
from pydantic import Field, model_validator
from planrag.schemas.parsing import Schema


class ChunkPolicy(Schema):
    version: Literal['chunk-1'] = 'chunk-1'
    max_chars: int = Field(default=800, ge=1)
    overlap_chars: int = Field(default=80, ge=0)

    @model_validator(mode='after')
    def check_overlap(self):
        if self.overlap_chars >= self.max_chars:
            raise ValueError('overlap_chars must be less than max_chars')
        return self


class MetadataTextPolicy(Schema):
    version: Literal['metadata-text-2'] = 'metadata-text-2'
    fields: tuple[str, ...] = ('knowledge_labels', 'knowledge_structure', 'metadata')

    @model_validator(mode='after')
    def check_fields(self):
        allowed = {'knowledge_labels', 'knowledge_structure', 'metadata'}
        if len(set(self.fields)) != len(self.fields) or not set(self.fields) <= allowed:
            raise ValueError('Unsupported or duplicate metadata embedding field')
        return self


class RetrievalChunk(Schema):
    chunk_id: str
    unit_id: str
    resource_id: str
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    page_content: str = Field(min_length=1)

    @model_validator(mode='after')
    def check_range(self):
        if self.end_char - self.start_char != len(self.page_content):
            raise ValueError('Chunk range does not match content')
        return self
