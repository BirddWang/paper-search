"""
Paper scraping entry point.

Usage:
  python grab_papers.py [--no-abstracts] [--workers N]
"""

import logging
import sys

from scrapers import grab_acl_papers, grab_aaai_papers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    fetch_abstracts = "--no-abstracts" not in sys.argv

    max_workers = 10
    for i, arg in enumerate(sys.argv):
        if arg == "--workers" and i + 1 < len(sys.argv):
            try:
                max_workers = int(sys.argv[i + 1])
            except ValueError:
                logger.warning(f"Invalid --workers value '{sys.argv[i+1]}', using default 10")

    logger.info(f"abstracts={fetch_abstracts}  workers={max_workers}")

    acl_papers = grab_acl_papers(
        years=["2024", "2025"],
        fetch_abstracts=fetch_abstracts,
        max_workers=max_workers,
    )
    logger.info(f"ACL total: {len(acl_papers)}")

    # aaai_papers = grab_aaai_papers(
    #     years=["2025"],
    #     max_workers=max_workers,
    # )
    # logger.info(f"AAAI total: {len(aaai_papers)}")

    # total = len(acl_papers) + len(aaai_papers)
    # logger.info(f"All done. Grand total: {total} papers")


if __name__ == "__main__":
    main()
