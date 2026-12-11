"""Sequential resumable annotation and separate offline Document export."""
import json
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from planrag.schemas.annotation import TeachingDocument
from planrag.schemas.context import AnnotationContext
from planrag.services.annotation_prompts import build_annotation_prompt
from planrag.services.annotation_service import AnnotationRun, AnnotationService

BATCH_VERSION = "annotation-batch-1"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                # Windows file scanners can briefly lock a just-written manifest.
                # Keep the old complete file until an atomic replacement succeeds.
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def load_context(path):
    return AnnotationContext.model_validate_json(Path(path).read_text(encoding="utf-8"))


def batch_signature(context, service):
    settings = service.client.settings
    prompt = build_annotation_prompt(context, include_page_content=service.options.include_page_content,
                                     max_prompt_chars=service.options.max_prompt_chars)
    value = {"batch_version": BATCH_VERSION, "prompt": prompt.fingerprint,
             "options": service.options.model_dump(), "model": settings.deepseek_model,
             "base_url": settings.deepseek_base_url, "thinking": "enabled",
             "reasoning_effort": settings.deepseek_reasoning_effort,
             "max_tokens": settings.deepseek_max_tokens,
             "timeout": settings.deepseek_timeout_seconds, "retries": settings.deepseek_max_retries}
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_run(run, context):
    if run.status != "success" or run.annotation is None or run.error_code is not None:
        raise ValueError("Annotation run is not successful")
    if run.unit_id != context.unit_id or run.context_fingerprint != context.fingerprint:
        raise ValueError("Annotation run belongs to a different context")
    context.validate_annotation(run.annotation)


def run_annotation_batch(paths, output_dir, *, service=None, force=False, retry_failed_only=False, progress=None):
    service = service or AnnotationService()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    failed_paths = None
    previous_units = []
    if retry_failed_only:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        previous_units = previous["units"]
        failed_paths = {e["input"] for e in previous["units"] if e["status"] in ("failed", "running")}
    # Aggregate new usage only, not historical usage from cache hits.
    summary = {"version": BATCH_VERSION, "successful": False, "units": previous_units, "new_calls": 0,
               "network_attempts": 0, "cache_hits": 0, "repairs": 0,
               "known_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
               "calls_without_usage": 0}
    seen = set()
    for path in paths:
        path = Path(path).resolve()
        if str(path) in seen:
            continue
        seen.add(str(path))
        if failed_paths is not None and str(path) not in failed_paths:
            continue
        entry = {"input": str(path), "status": "running", "cache_hit": False}
        summary["units"] = [e for e in summary["units"] if e["input"] != str(path)]
        summary["units"].append(entry)
        write_json(manifest, summary)
        try:
            context = load_context(path)
            signature = batch_signature(context, service)
            entry.update(unit_id=context.unit_id, signature=signature,
                         run_ref=f"runs/{signature}.json", context_ref=f"contexts/{signature}.json")
            run_path, context_path = root / entry["run_ref"], root / entry["context_ref"]
            run = None
            if run_path.exists() and not force:
                try:
                    envelope = json.loads(run_path.read_text(encoding="utf-8"))
                    candidate = AnnotationRun.model_validate(envelope["run"])
                    if envelope["signature"] != signature:
                        raise ValueError("Cache signature mismatch")
                    validate_run(candidate, context)
                    run = candidate
                    entry["cache_hit"] = True
                    summary["cache_hits"] += 1
                except (ValueError, KeyError, TypeError):
                    entry["cache_invalid_or_failed"] = True
            write_json(context_path, context.model_dump(mode="json"))
            write_json(manifest, summary)
            if run is None:
                run = service.run(context)
                for attempt in run.attempts:
                    summary["repairs"] += attempt.phase == "repair"
                    if attempt.call:
                        summary["new_calls"] += 1
                        summary["network_attempts"] += attempt.call.attempts
                        if attempt.call.usage.total_tokens is None:
                            summary["calls_without_usage"] += 1
                        for key in summary["known_usage"]:
                            summary["known_usage"][key] += getattr(attempt.call.usage, key) or 0
                write_json(run_path, {"signature": signature, "run": run.model_dump(mode="json")})
            entry.update(status=run.status, error_code=run.error_code)
        except Exception as exc:
            # One malformed file or failed unit does not abort the batch.
            entry.update(status="failed", error_code=type(exc).__name__)
        summary["successful"] = bool(summary["units"]) and all(e["status"] == "success" for e in summary["units"])
        write_json(manifest, summary)
        if progress:
            progress(entry)
    summary["successful"] = bool(summary["units"]) and all(e["status"] == "success" for e in summary["units"])
    write_json(manifest, summary)
    return summary


def annotation_to_document(context: AnnotationContext, run: AnnotationRun):
    """Independent conversion; checks context rules before dropping evidence."""
    context = AnnotationContext.model_validate_json(context.model_dump_json())
    run = AnnotationRun.model_validate_json(run.model_dump_json())
    validate_run(run, context)
    return TeachingDocument.from_annotation(run.annotation, context.document_source,
        original_content=context.page_content).to_document()


def export_annotation_documents(batch_dir, output_dir):
    root, output = Path(batch_dir).resolve(), Path(output_dir).resolve()
    if output == root:
        raise ValueError("Document output must differ from batch directory")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = []
    output.mkdir(parents=True, exist_ok=True)
    for entry in manifest["units"]:
        result = {"input": entry["input"], "status": "failed"}
        entries.append(result)
        try:
            if entry["status"] != "success":
                raise ValueError("Unsuccessful annotation")
            signature = entry["signature"]
            # Never trust file paths embedded in a manifest for local reads.
            if len(signature) != 64 or any(c not in "0123456789abcdef" for c in signature):
                raise ValueError("Invalid signature")
            context = load_context(root / "contexts" / f"{signature}.json")
            envelope = json.loads((root / "runs" / f"{signature}.json").read_text(encoding="utf-8"))
            if envelope["signature"] != signature:
                raise ValueError("Run signature mismatch")
            document = annotation_to_document(context, AnnotationRun.model_validate(envelope["run"]))
            write_json(output / f"{signature}.document.json", {
                "page_content": document.page_content, "metadata": document.metadata})
            result.update(status="success", output=f"{signature}.document.json")
        except Exception as exc:
            result["error_code"] = type(exc).__name__
    summary = {"document_schema": "teaching-document-4.0",
               "successful": bool(entries) and all(e["status"] == "success" for e in entries), "units": entries}
    write_json(output / "manifest.json", summary)
    return summary
