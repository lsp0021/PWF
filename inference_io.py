"""Manage inference artifacts, file hashes and execution logs."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class StagePaths:
    root: Path

    @property
    def model(self):
        return self.root / 'model'

    @property
    def record(self):
        return self.root / 'record'

    @property
    def result(self):
        return self.root / 'result'


def stage_paths(root, *, create_model=False):
    paths = StagePaths(Path(root).resolve())
    if create_model:
        paths.model.mkdir(parents=True, exist_ok=True)
    for folder in (paths.record, paths.result):
        folder.mkdir(parents=True, exist_ok=True)
    return paths


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_artifact(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source != destination:
        shutil.copy2(source, destination)
    return destination


def write_record(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data, updated_at=datetime.now(timezone.utc).isoformat())
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def run_logged(command, cwd, env, log_path):
    """Stream subprocess output (including progress carriage returns) to terminal and log."""
    import codecs
    import subprocess
    import sys

    environment = dict(env, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    with Path(log_path).open('w', encoding='utf-8') as log:
        with subprocess.Popen(
            command, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0
        ) as process:

            def publish(value):
                log.write(value)
                log.flush()
                sys.stderr.write(value)
                sys.stderr.flush()

            while True:
                chunk = process.stdout.read(4096)
                if not chunk:
                    break
                publish(decoder.decode(chunk))
            publish(decoder.decode(b'', final=True))
            returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
