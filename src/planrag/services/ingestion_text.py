"""Pure text preparation. Never rewrites source text or metadata."""
import hashlib
import json
import re
from collections.abc import Mapping
from langchain_core.documents import Document
from planrag.schemas.annotation import TeachingDocument
from planrag.schemas.ingestion import ChunkPolicy, MetadataTextPolicy, RetrievalChunk


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def as_teaching_document(document):
    if isinstance(document, Document):
        return TeachingDocument.from_document(document)
    if isinstance(document, TeachingDocument):
        return TeachingDocument.model_validate_json(document.model_dump_json())
    return TeachingDocument.model_validate(document)


def split_document(document, policy=None):
    doc = as_teaching_document(document)
    policy = policy or ChunkPolicy()
    text = doc.page_content
    # Prefer paragraph/line boundaries. Keep all whitespace in exact source slices.
    boundaries = [m.end() for m in re.finditer(r'\n+', text)] + [len(text)]
    chunks, start = [], 0
    while start < len(text):
        limit = min(start + policy.max_chars, len(text))
        choices = [b for b in boundaries if start < b <= limit and text[start:b].strip()]
        end = max(choices) if choices else limit
        forced = not choices and end < len(text)
        content = text[start:end]
        if not content.strip():
            # Preserve exact text: fail rather than silently discard large blank spans.
            raise ValueError('Whitespace-only chunk; normalize source layout explicitly before ingestion')
        # Whitespace-only spans remain covered by adjacent ranges whenever possible.
        chunk_id = 'chunk_' + digest([doc.metadata.resource_id, doc.metadata.unit_id,
                                      digest(text), policy.model_dump(), start, end])
        chunks.append(RetrievalChunk(chunk_id=chunk_id, unit_id=doc.metadata.unit_id,
            resource_id=doc.metadata.resource_id, chunk_index=len(chunks), start_char=start,
            end_char=end, page_content=content))
        start = end - policy.overlap_chars if forced else end
    return chunks


def flatten_metadata(metadata):
    """Stable JSON leaf paths, with escaped keys and array indices; omit empty values."""
    if hasattr(metadata, 'model_dump'):
        metadata = metadata.model_dump(mode='json')
    if not isinstance(metadata, Mapping):
        raise ValueError('metadata must be an object')
    result = {}
    def visit(value, path):
        if isinstance(value, Mapping):
            for key in sorted(value):
                if not isinstance(key, str):
                    raise ValueError('JSON object keys must be strings')
                visit(value[key], path + '[' + json.dumps(key, ensure_ascii=False) + ']')
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f'{path}[{index}]')
        elif value is not None and value != '':
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError('Not a JSON value')
            json.dumps(value, allow_nan=False)
            result[path] = value
    visit(metadata, '$')
    return result


def build_metadata_texts(flat_metadata, policy=None):
    """Group flattened leaves by scoring field, preserving nested association paths."""
    policy = policy or MetadataTextPolicy()
    result = {}
    for field in policy.fields:
        members = ('teaching_role', 'teaching_method', 'subject', 'grade') if field == 'metadata' else (field,)
        lines = []
        for member in members:
            prefix = '$[' + json.dumps(member) + ']'
            for path, value in flat_metadata.items():
                nested = '$["metadata"]' + prefix[1:]
                matched = prefix if path == prefix or path.startswith(prefix + '[') else nested
                if path == matched or path.startswith(matched + '['):
                    if '["evidence_ids"]' in path:
                        continue
                    label = member + path[len(matched):]
                    lines.append(f'{label}: {value}')
        if lines:
            result[field] = '\n'.join(lines)
    return result
