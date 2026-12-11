"""Sync or verify the README.md metrics table against experiments/runs.jsonl."""

import argparse
import sys
from pathlib import Path

from persian_stt.tracker import build_synced_readme, load_runs, sync_readme_table

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RUNS = ROOT / "experiments" / "runs.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README is out of sync.")
    args = parser.parse_args()

    if args.check:
        current = README.read_text(encoding="utf-8")
        expected = build_synced_readme(current, load_runs(RUNS))
        if current != expected:
            print("README.md metrics table is out of sync with experiments/runs.jsonl", file=sys.stderr)
            return 1
        print("README.md metrics table is in sync.")
        return 0

    changed = sync_readme_table(README, RUNS)
    print("Updated README.md metrics table." if changed else "README.md already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
