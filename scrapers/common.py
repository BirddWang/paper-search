"""Shared HTTP and storage utilities for all scrapers."""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/91.0.4472.124 Safari/537.36"
    )
}


def fetch_page(url: str, max_retries: int = 3) -> Optional[str]:
    """Fetch a webpage with retry and exponential backoff."""
    for attempt in range(max_retries):
        try:
            logger.info(f"Fetching: {url}")
            response = requests.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.warning(f"Attempt {attempt + 1} failed for {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error(f"Failed to fetch {url} after {max_retries} attempts")
                return None


def save_conference_papers(papers: List[Dict], year: str, slug: str) -> Path:
    """Save papers to data/orig/{year}/{slug}.jsonl (one JSON object per line)."""
    output_dir = Path("data") / "orig" / year
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{slug}.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(papers)} papers to {output_path}")
    return output_path
