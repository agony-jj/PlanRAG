"""Provider-neutral OCR contract shared by all four parsers."""

from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from planrag.schemas.parsing import ParsedBlock, ParseIssue, Schema, Status

OCRTask = Literal["text", "text_location", "table", "formula"]


class OCRResult(Schema):
    model: str
    task: Literal["text", "text_location", "table", "formula"]
    status: Status
    blocks: list[ParsedBlock] = Field(default_factory=list)
    raw_response_ref: str | None = None
    issues: list[ParseIssue] = Field(default_factory=list)
    cache_hit: bool = False


@runtime_checkable
class OCRClient(Protocol):
    def recognize(self, image_path: Path, *, image_id: str,
                  task: Literal["text", "text_location", "table", "formula"] = "text_location") -> OCRResult:
        """Return image-local blocks; caller maps positions back to the resource."""
        ...
