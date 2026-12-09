"""Paths anchored to this distribution; source checks reject unknown changes."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data/poses'


def source_path(name):
    """Resolve a unique source basename without relying on the working directory."""
    matches = [p for folder in ('hand_kinematics', 'analyses', 'validation', 'tests', 'certification')
               for p in (ROOT/folder).rglob(name) if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f'Expected one source named {name!r}; found {len(matches)}')
    return matches[0]


def source_matches(name, expected_digest):
    return hashlib.sha256(source_path(name).read_bytes()).hexdigest() == expected_digest
