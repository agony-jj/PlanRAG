"""Integrity-checked local upload checkpoints; credentials are never serialized."""
import json
import os
from hashlib import sha256
from pathlib import Path
import shutil
from uuid import uuid4
from planrag.services.annotation_batch import write_json


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def cache_key(source, fingerprint, settings, native_only, namespace):
    config = settings.model_dump(mode='json')
    config.pop('data_dir', None)
    # Conservative invalidation includes all implementation source changes.
    package = Path(__file__).resolve().parents[1]
    code = [(str(p.relative_to(package)), digest_file(p)) for p in sorted(package.rglob('*.py'))]
    return sha256(json.dumps([str(source), fingerprint, config, native_only, namespace, code],
                             sort_keys=True).encode()).hexdigest()


def restore(cache_root, key, destination):
    try:
        index = json.loads((cache_root / (key + '.json')).read_text(encoding='utf-8'))
        token = index['snapshot']
        if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
            return False
        snapshot = cache_root / token
        for name, checksum in index['files'].items():
            path = (snapshot / name).resolve()
            path.relative_to(snapshot.resolve())
            if path.is_symlink() or digest_file(path) != checksum:
                return False
        if not index['files']:
            return False
        for name in index['files']:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (snapshot / name).read_bytes()
            if target.suffix == '.json':
                value = json.loads(data)
                def rebase(v):
                    if isinstance(v, str):
                        return v.replace(index['origin'], str(destination))
                    if isinstance(v, list): return [rebase(x) for x in v]
                    if isinstance(v, dict): return {k: rebase(x) for k, x in v.items()}
                    return v
                target.write_text(json.dumps(rebase(value), ensure_ascii=False), encoding='utf-8')
            else:
                target.write_bytes(data)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish(cache_root, key, origin):
    token = uuid4().hex
    snapshot = cache_root / token
    snapshot.mkdir(parents=True)
    files = {}
    for folder in ('parsed', 'artifacts', 'annotations'):
        base = origin / folder
        if base.exists():
            def scan_error(error):
                raise error
            for directory, dirs, names in os.walk(base, topdown=True, onerror=scan_error, followlinks=False):
                # Old renderer versions left live/locked LibreOffice profiles in
                # render/lo-*; these are never durable parse/OCR artifacts.
                dirs[:] = [name for name in dirs if not (Path(directory).name == 'render' and name.startswith('lo-'))
                           and not (Path(directory) / name).is_symlink()]
                for filename in names:
                    path = Path(directory) / filename
                    if path.is_symlink() or filename.endswith('.tmp'):
                        continue
                    name = path.relative_to(origin).as_posix()
                    target = snapshot / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    files[name] = digest_file(target)
    write_json(cache_root / (key + '.json'), dict(snapshot=token, origin=str(origin), files=files))
