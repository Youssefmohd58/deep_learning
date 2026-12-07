"""Portable paths for generated colorization artifacts."""
from pathlib import Path

from src.utils.config import PROJECT_ROOT


def portable_path(path) -> str:
    """Serialize project files relatively; hide machine-specific roots for external files."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return f'external/{resolved.name}'
