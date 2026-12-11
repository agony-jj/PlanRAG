"""Resume by revalidating the original inputs in a new auditable run."""
from pathlib import Path
from planrag.schemas.upload import UploadRun
from planrag.services.upload_run import UploadRecorder
from planrag.services.upload_batch import upload_many


def resume_upload(directory, **options):
    directory = Path(directory).resolve()
    prior = UploadRun.model_validate_json((directory / 'run.json').read_text(encoding='utf-8'))
    if prior.status == 'running':
        # Caller must have stopped the original writer before explicit resume.
        UploadRecorder.recover_interrupted(directory)
    return upload_many([r.source for r in prior.resources], database_path=prior.database_path,
                       output_root=directory.parent, **options)
