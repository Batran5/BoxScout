"""Paths and JSON I/O for the per-clip artifact folder: outputs/<clip_stem>/."""

import json
from pathlib import Path
from typing import Any


class ClipArtifacts:
    def __init__(self, clip: Path, outputs_root: Path = Path("outputs")):
        self.clip = Path(clip)
        self.dir = Path(outputs_root) / self.clip.stem

    def path(self, name: str) -> Path:
        return self.dir / name

    def exists(self, *names: str) -> bool:
        return all(self.path(n).exists() for n in names)

    def write_json(self, name: str, data: Any) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(p)  # a half-written file never looks like a finished stage
        return p

    def read_json(self, name: str) -> Any:
        return json.loads(self.path(name).read_text(encoding="utf-8"))
