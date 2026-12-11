"""Shared parser contract; no service is contacted during construction."""

from abc import ABC, abstractmethod
from hashlib import sha256
from pathlib import Path
from typing import ClassVar
from uuid import NAMESPACE_URL, uuid5

from planrag.config import Settings
from planrag.schemas.parsing import Format, ParsedResource, ResourceInfo
from planrag.services.ocr_client import OCRClient


class ParseError(RuntimeError):
    """Fatal input/parser error; local failures belong in ParseIssue."""


class UnsupportedFormatError(ParseError):
    pass


def detect_format(path: Path) -> Format:
    formats: dict[str, Format] = {".docx": "docx", ".pptx": "pptx", ".pdf": "pdf",
                                  ".png": "image", ".jpg": "image", ".jpeg": "image"}
    try:
        return formats[path.suffix.lower()]
    except KeyError:
        raise UnsupportedFormatError(f"Unsupported file extension: {path.suffix}") from None


def stable_id(resource_id: str, version: int, kind: str, source_key: str) -> str:
    """Caller supplies stable structural keys, e.g. XML path or slide/shape ID."""
    import json
    value = json.dumps([resource_id, version, kind, source_key], ensure_ascii=False)
    return f"{kind}_{uuid5(NAMESPACE_URL, value).hex}"


class BaseParser(ABC):
    format: ClassVar[Format]

    def __init__(self, settings: Settings | None = None, ocr_client: OCRClient | None = None):
        self.settings = settings if settings is not None else Settings()
        self.ocr_client = ocr_client

    def prepare_resource(self, path: Path, *, resource_id: str | None = None,
                         resource_version: int = 1) -> ResourceInfo:
        path = Path(path).resolve()
        if not path.is_file():
            raise ParseError("Input must be an existing file")
        if detect_format(path) != self.format:
            raise UnsupportedFormatError(f"Parser expects {self.format}")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        # Default identifies the original path; caller can supply a durable catalog ID.
        rid = resource_id or f"resource_{uuid5(NAMESPACE_URL, path.as_uri()).hex}"
        return ResourceInfo(resource_id=rid, resource_version=resource_version,
                            source_path=path, format=self.format, sha256=digest.hexdigest())

    @abstractmethod
    def parse(self, path: Path, *, resource_id: str | None = None,
              resource_version: int = 1) -> ParsedResource:
        """Extract initial units. Never silently present unimplemented parsing as success."""
        raise NotImplementedError
