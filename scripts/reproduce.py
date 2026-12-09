"""Regenerate and replay the supplied ROM certificate, then compare its bounds.

Run from the repository root: python scripts/reproduce.py
An optional --output-dir selects a new directory for the generated record.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/reproduction"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    command = [sys.executable, str(ROOT / "run.py")]
    subprocess.run(command + [
        "certify-rom", "--input", str(ROOT / "examples/rom_case.json"),
        "--bits", "80", "--max-nodes", "31", "--output-dir", str(output),
    ], check=True)
    subprocess.run(command + ["replay", "--input", str(output / "case_0001.json")], check=True)

    expected = json.loads((ROOT / "examples/expected/rom/case_0001.json").read_text())
    actual = json.loads((output / "case_0001.json").read_text())
    # Timestamps and Python patch versions are metadata, not numerical results.
    for key in ("inputs", "result", "coverage_check", "source_sha256", "strategy"):
        if actual[key] != expected[key]:
            raise SystemExit(f"FAIL: regenerated {key} differs from the saved example")
    if actual["result"]["status"] != "CERTIFIED":
        raise SystemExit("FAIL: the example was not certified")
    print("PASS: certificate regenerated, replayed, and matched the saved exact result.")


if __name__ == "__main__":
    main()
