"""
CLI script to ingest documents into the vector database.

Usage:
    python -m src.tools.ingest              # ingest all files in data/sample_docs/
    python -m src.tools.ingest file1.pdf file2.txt
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is importable
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from configs.settings import settings
from src.tools.vector_store import ingest_documents

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    args = sys.argv[1:]

    if args:
        file_paths = [Path(a) for a in args]
    else:
        docs_dir = settings.sample_docs_dir
        if not docs_dir.exists():
            logger.error("No sample docs directory found at %s", docs_dir)
            sys.exit(1)

        file_paths = sorted(
            p for p in docs_dir.iterdir()
            if p.suffix.lower() in {".pdf", ".txt", ".md"}
        )

    if not file_paths:
        logger.error("No documents found to ingest.")
        sys.exit(1)

    logger.info("Ingesting %d file(s)...", len(file_paths))
    count = ingest_documents(file_paths)
    logger.info("Done — %d chunks stored in vector DB.", count)


if __name__ == "__main__":
    main()
