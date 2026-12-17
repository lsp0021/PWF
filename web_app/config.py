"""Server-owned inference settings, never accepted from browser uploads."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from common.paths import DEFAULT_FOLD, RESULT_ROOT, checkpoints_for_fold, resolve_checkpoint_root


@dataclass
class Settings:
    storage: Path = Path(os.environ.get('OUTPUT_PATH') or RESULT_ROOT / 'web_runs')
    device: str = 'cuda:0'
    checkpoint_root: Path | None = None
    fold: int = DEFAULT_FOLD
    max_file_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    max_pending_jobs: int = 16
    timeout_seconds: int = 900

    def __post_init__(self):
        self.storage = Path(self.storage).expanduser().resolve()
        self.checkpoint_root = resolve_checkpoint_root(self.checkpoint_root)

    @property
    def checkpoints(self):
        return checkpoints_for_fold(self.fold, self.checkpoint_root)

    def require_checkpoints(self):
        paths = self.checkpoints
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f'Missing checkpoint for fold {self.fold}: {path}')
        return paths

    def serializable(self):
        return dict(checkpoint_root=str(self.checkpoint_root), fold=self.fold, device=self.device)


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    # Windows can briefly deny replacing a JSON file while an HTTP poll has it open.
    for attempt in range(50):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if os.name != 'nt' or attempt == 49:
                raise
            time.sleep(0.02)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
