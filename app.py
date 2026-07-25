#!/usr/bin/env python
"""AfyaPlus Health - interactive CLI entrypoint.

Runs the full pipeline (mask -> route -> agent -> demask) in a loop so
multi-turn session memory is visible across turns. Type 'exit' or
'quit' to stop.

Usage:
    python app.py
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from afyaplus.pipeline import AfyaPlusPipeline  # noqa: E402


async def main() -> None:
    print("=" * 72)
    print("AfyaPlus Health - RAG-Powered Insurance & Clinical Routing Assistant")
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 72)

    pipeline = AfyaPlusPipeline()
    session_id = str(uuid.uuid4())

    while True:
        try:
            raw_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not raw_text:
            continue
        if raw_text.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        result = await pipeline.handle(raw_text, session_id=session_id)
        print(f"[route: {result.route} | pii_detected: {result.pii_detected}]")
        print(f"AfyaPlus: {result.final_text}")


if __name__ == "__main__":
    asyncio.run(main())
