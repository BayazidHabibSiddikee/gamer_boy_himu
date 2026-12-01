#!/usr/bin/env python3
"""Merge worker manifests from several harvest runs into one namespaced manifest.

Worker IDs (w0/w1/...) and sample keys repeat across runs, so each row gets a
`source` tag and a globally unique `uid`. The original `key` and `shard` are
kept unchanged so WebDataset tar members can still be located.

Usage:
  python3 harvest/merge_manifests.py --out harvest_out/combined_manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SOURCES = {
    "main": "harvest_out",
    "burst1": "harvest_burst",
    "burst2": "harvest_burst2",
    "burst3": "harvest_burst3",
    "burst4": "harvest_burst4",
    "burst5": "harvest_burst5",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="harvest_out/combined_manifest.jsonl")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out.open("w", encoding="utf-8") as target:
        for source, folder in SOURCES.items():
            d = root / folder
            n = 0
            for path in sorted(d.glob("manifest_w*.jsonl")):
                with path.open(encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:  # partially written line
                            continue
                        row["source"] = source
                        row["uid"] = f"{source}_{row.get('key')}"
                        target.write(json.dumps(row) + "\n")
                        n += 1
            counts[source] = n
    print(json.dumps({"counts": counts, "total": sum(counts.values()), "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
