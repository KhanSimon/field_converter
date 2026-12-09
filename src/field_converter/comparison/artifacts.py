from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable


def file_fingerprint(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def record_artifacts(paths: Iterable[Path]) -> dict[str, dict[str, int]]:
    return {str(path): file_fingerprint(path) for path in paths}


def completion_is_current(state: dict[str, Any]) -> bool:
    """Missing outputs can be regenerated; modified frozen outputs are refused."""
    if state.get("status") != "complete":
        return False
    fingerprints = state.get("artifact_fingerprints")
    if not fingerprints:
        return False
    missing = False
    for name, expected in fingerprints.items():
        path = Path(name)
        if not path.is_file():
            missing = True
        elif file_fingerprint(path) != expected:
            raise ValueError(f"Completed experiment artifact changed: {path}")
    return not missing
