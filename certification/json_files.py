"""Read JSON inputs and save new outputs without overwriting existing files."""

import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: str | Path) -> Any:
    """Read a JSON file; relative paths use the terminal's current directory."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path: str | Path, value: Any) -> None:
    """Save JSON to a new file, creating parent directories when needed.

    FileExistsError prevents an accidental replacement of an earlier result.
    NaN and infinity are rejected because they are not valid JSON numbers.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path: str | Path) -> str:
    """Return a SHA-256 fingerprint used to detect changed files."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
