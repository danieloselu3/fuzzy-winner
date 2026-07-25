#!/usr/bin/env python
"""CLI to (re)build the persistent AfyaPlus knowledge vault.

Usage:
    python scripts/build_index.py             # build if missing, else reuse
    python scripts/build_index.py --rebuild    # force re-ingestion
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afyaplus.knowledge.ingest import build_or_load_index, get_vault_chunk_count  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Build or load the AfyaPlus knowledge vault."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-ingestion even if a persisted index already exists.",
    )
    args = parser.parse_args()

    build_or_load_index(force_rebuild=args.rebuild)
    print(f"Knowledge vault ready with {get_vault_chunk_count()} indexed chunks.")


if __name__ == "__main__":
    main()
