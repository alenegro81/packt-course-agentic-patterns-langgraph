"""Build the course dataset (ADR-0003).

    python scripts/build_dataset.py fetch          # SEC EDGAR -> data/processed/  (needs EDGAR_USER_AGENT)
    python scripts/build_dataset.py load           # data/processed/ -> Neo4j      (offline)
    python scripts/build_dataset.py load --reset   # delete the course nodes first

Learners only run `load`: `data/processed/` ships with the course.
"""

import argparse
import logging
import time

from agentic_patterns.dataset.fetch import fetch_all, processed_dir
from agentic_patterns.dataset.load import load_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("fetch", help="download filings and facts from SEC EDGAR into data/processed/")
    load = sub.add_parser("load", help="load data/processed/ into Neo4j, with embeddings")
    load.add_argument("--reset", action="store_true", help="delete the course nodes first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    started = time.perf_counter()
    if args.stage == "fetch":
        counts = fetch_all()
        print(f"\nWrote {processed_dir()}:")
    else:
        counts = load_all(clear=args.reset)
        print("\nNodes in Neo4j:")
    for name, n in counts.items():
        print(f"  {name:<10} {n:>7,}")
    print(f"Done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
