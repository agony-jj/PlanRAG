"""Shared defaults for the local PlanRAG workspace; no credentials."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = PROJECT_ROOT / 'data/upload-stage5-live.db'
DEFAULT_UPLOADS = PROJECT_ROOT / 'data/upload-stage5-live-runs'


def new_lesson_directory():
    return PROJECT_ROOT / 'data/lessons' / (datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8])
