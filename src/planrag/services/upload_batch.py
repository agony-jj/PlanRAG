"""Deterministic local discovery and sequential resource-isolated uploads."""
import os
from pathlib import Path
import stat

from planrag.schemas.upload import DiscoveryRecord
from planrag.services.upload_run import UploadRecorder, safe_path
from planrag.services.upload_pipeline import _execute_resource

SUPPORTED = {'.docx', '.pptx', '.pdf', '.png', '.jpg', '.jpeg'}


def discover_upload_inputs(inputs, *, recursive=False, exclude=()):
    """Explicit files are validated in preflight; directories select supported files.

    No directory links/junctions are traversed. Explicit file links resolve to
    their canonical target and are deduplicated with other references to it.
    """
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    values = list(inputs)
    for value in values:
        safe_path(value)
    roots = sorted([str(Path(p).absolute()) for p in values], key=lambda p: (os.path.normcase(p), p))
    if not roots:
        raise ValueError('At least one input is required')
    exclusions = [Path(safe_path(p)) for p in exclude]
    candidates, records = {}, []

    def record(path, outcome, reason):
        records.append(DiscoveryRecord(path=str(path), outcome=outcome, reason=reason))

    def excluded(path):
        path = path.resolve()
        return any(path == e or e in path.parents for e in exclusions)

    def linked(path):
        return path.is_symlink() or (os.name == 'nt' and
            bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT))

    def add(path):
        path = path.resolve()
        if excluded(path):
            record(path, 'ignored', 'excluded')
            return
        key = os.path.normcase(str(path))
        if key in candidates:
            record(path, 'duplicate', 'duplicate')
        else:
            candidates[key] = path
            record(path, 'selected', 'file')

    def scan(directory):
        if excluded(directory):
            record(directory, 'ignored', 'excluded')
            return
        try:
            if linked(directory):
                record(directory, 'ignored', 'link')
                return
            with os.scandir(directory) as stream:
                entries = sorted(stream, key=lambda e: (os.path.normcase(e.name), e.name))
        except OSError:
            record(directory, 'failed', 'scan_failed')
            return
        if not entries:
            record(directory, 'ignored', 'empty_directory')
        for entry in entries:
            path = Path(entry.path)
            try:
                if excluded(path.resolve()):
                    record(path, 'ignored', 'excluded')
                elif linked(path):
                    record(path, 'ignored', 'link')
                elif entry.is_dir(follow_symlinks=False):
                    if recursive:
                        scan(path)
                    else:
                        record(path, 'ignored', 'subdirectory')
                elif path.suffix.lower() in SUPPORTED:
                    add(path)
                else:
                    record(path, 'ignored', 'unsupported')
            except OSError:
                record(path, 'failed', 'scan_failed')

    for value in roots:
        path = Path(value)
        if path.is_dir():
            scan(path)
        else:
            add(path)
    return [candidates[k] for k in sorted(candidates)], records


def upload_many(inputs, *, database_path, output_root='data/uploads', recursive=False, progress=None, **options):
    """One task, separate artifacts and transaction per resource. No paid retries here."""
    sources, discovery = discover_upload_inputs(inputs, recursive=recursive,
                                                exclude=[output_root, database_path])
    recorder = UploadRecorder.create(output_root, sources, database_path, discovery=discovery)
    recorder.progress = progress
    if progress:
        progress(dict(run_id=recorder.run.run_id, event='run_created', directory=str(recorder.directory)))
    try:
        for resource in recorder.run.resources:
            _execute_resource(recorder, resource.input_id,
                              work_dir=recorder.directory / resource.input_id, **options)
    except (KeyboardInterrupt, SystemExit):
        # Close remaining work without swallowing the user's stop request.
        UploadRecorder.recover_interrupted(recorder.directory)
        raise
    # Bookkeeping failures intentionally propagate; original run remains auditable.
    return recorder.finalize()
