"""AAAI scraper (via AAAI OJS).

Each AAAI conference is split into numbered volumes on OJS.
AAAI 2025 uses volumes 624–651.

Saves to: data/orig/{year}/aaai-{volume}.jsonl
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from bs4 import BeautifulSoup

from .common import fetch_page, save_conference_papers

logger = logging.getLogger(__name__)

OJS_BASE = "https://ojs.aaai.org/index.php/AAAI/issue/view"

# Volume ranges per year (inclusive)
VOLUMES = {
    "2025": range(624, 652),   # volumes 624–651
}


def _fetch_abstract(paper: Dict) -> Dict:
    html = fetch_page(paper["url"])
    if not html:
        paper["abstract"] = ""
        return paper

    soup = BeautifulSoup(html, "html.parser")
    section = soup.find("section", class_="item abstract")
    if section:
        text = section.get_text(separator=" ", strip=True)
        if text.lower().startswith("abstract"):
            text = text[8:].strip()
        paper["abstract"] = text
    else:
        paper["abstract"] = ""

    return paper


def _scrape_volume(volume: int, year: str, max_workers: int) -> List[Dict]:
    url = f"{OJS_BASE}/{volume}"
    html = fetch_page(url)
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    papers = []

    for idx, article in enumerate(soup.find_all("div", class_="obj_article_summary")):
        title_tag = article.find("h3", class_="title")
        if not title_tag:
            continue
        link = title_tag.find("a")
        if not link:
            continue

        papers.append({
            "title": link.get_text(strip=True),
            "url": link["href"],
            "conference": f"AAAI {year}",
            "paper_type": "long",
            "volume_id": f"aaai-{volume}",
        })

    logger.info(f"[AAAI] Volume {volume}: {len(papers)} papers found")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_fetch_abstract, p): p for p in papers}
        done = 0
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                futures[fut]["abstract"] = ""
                logger.error(f"Abstract fetch failed: {e}")
            done += 1
            if done % 50 == 0:
                logger.info(f"  Progress: {done}/{len(papers)}")

    return papers


def grab_aaai_papers(
    years: List[str] = None,
    max_workers: int = 10,
) -> List[Dict]:
    """Scrape AAAI papers for the given years (default: all configured years).

    Saves one JSONL per volume: data/orig/{year}/aaai-{volume}.jsonl
    Returns all collected papers.
    """
    if years is None:
        years = list(VOLUMES.keys())

    all_papers = []

    for year in years:
        if year not in VOLUMES:
            logger.warning(f"No AAAI volumes configured for {year}")
            continue

        volumes = list(VOLUMES[year])
        logger.info(f"[AAAI] Scraping {len(volumes)} volumes for {year}")

        for volume in volumes:
            papers = _scrape_volume(volume, year, max_workers)
            save_conference_papers(papers, year, f"aaai-{volume}")
            all_papers.extend(papers)
            time.sleep(1)

    return all_papers
