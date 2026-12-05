"""Safe workspace-relative output path handling."""

from __future__ import annotations

from pathlib import Path


def workspace_output_path(path: Path) -> Path:
    root = Path.cwd().resolve()
    destination = path.resolve()
    try:
        destination.relative_to(root)
    except ValueError:
        raise ValueError("Output path must be inside the workspace") from None
    return destination
