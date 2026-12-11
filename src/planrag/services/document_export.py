"""Load only documents explicitly listed in a successful export."""
import json
import re
from pathlib import Path
from planrag.schemas.annotation import TeachingDocument


def load_documents(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('document_schema') != 'teaching-document-4.0' or not manifest.get('successful'):
        raise ValueError('A successful teaching-document-4.0 export is required')
    documents = []
    for entry in manifest['units']:
        name = entry.get('output', '')
        if entry.get('status') != 'success' or not re.fullmatch(r'[a-f0-9]{64}\.document\.json', name):
            raise ValueError('Invalid Document export entry')
        documents.append(TeachingDocument.model_validate_json((root / name).read_text(encoding='utf-8')))
    if not documents:
        raise ValueError('Empty Document export')
    return documents
