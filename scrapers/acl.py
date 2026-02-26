"""ACL Anthology scraper.

Covers ACL, EMNLP, NAACL, EACL, CoLING, and their Findings volumes.
Saves to: data/orig/{year}/{volume_slug}.jsonl
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .common import fetch_page, save_conference_papers

logger = logging.getLogger(__name__)

BASE_URL = "https://aclanthology.org"

CONFERENCES = {
    "2024": [
        "2024.acl-long",
        "2024.acl-short",
        "2024.findings-acl",
        "2024.naacl-long",
        "2024.naacl-short",
        "2024.findings-naacl",
        "2024.emnlp-main",
        "2024.findings-emnlp",
        "2024.eacl-long",
        "2024.eacl-short",
        "2024.coling-main",
    ],
    "2025": [
        "2025.acl-long",
        "2025.acl-short",
        "2025.findings-acl",
        "2025.naacl-long",
        "2025.naacl-short",
        "2025.findings-naacl",
        "2025.emnlp-main",
        "2025.findings-emnlp",
        "2025.coling-main",
    ],
}


def _parse_volume_page(html: str, volume_id: str) -> List[Dict]:
    soup = BeautifulSoup(html, "lxml")

    year, slug = volume_id.split(".", 1)          # "2024", "acl-long"
    conf_name = slug.split("-")[0].upper()         # "ACL"

    if "long" in slug:
        paper_type = "long"
    elif "short" in slug:
        paper_type = "short"
    elif "findings" in slug:
        paper_type = "findings"
    elif "main" in slug:
        paper_type = "main"
    else:
        paper_type = "unknown"

    # ACL Anthology structure (as of 2025):
    #   <span class="d-block">
    #     <strong><a class="align-middle" href="/2024.acl-long.1/">Title</a></strong>
    #     <a href="/people/.../">Author</a> | ...
    #   </span>
    # Entry .0 is the proceedings title itself — skip it.
    paper_href_re = re.compile(rf"/{re.escape(volume_id)}\.\d+/$")

    papers = []
    for span in soup.find_all("span", class_="d-block"):
        try:
            strong = span.find("strong")
            if not strong:
                continue
            link = strong.find("a")
            if not link:
                continue
            href = link.get("href", "")
            if not paper_href_re.search(href):
                continue
            # skip .0 (proceedings front matter)
            if href.rstrip("/").endswith(".0"):
                continue
            papers.append({
                "title": link.get_text(strip=True),
                "url": urljoin(BASE_URL, href),
                "conference": f"{conf_name} {year}",
                "paper_type": paper_type,
                "volume_id": volume_id,
            })
        except Exception as e:
            logger.warning(f"Error parsing entry in {volume_id}: {e}")

    return papers


def _fetch_abstract(paper_url: str) -> Optional[str]:
    html = fetch_page(paper_url)
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "lxml")

        section = soup.find("div", class_="acl-abstract")
        if section:
            return section.get_text(strip=True)

        for card in soup.find_all("div", class_="card-body"):
            h = card.find("h5")
            if h and "abstract" in h.get_text().lower():
                text = card.get_text(strip=True)
                return re.sub(r"^Abstract\s*", "", text, flags=re.IGNORECASE)

        return None
    except Exception as e:
        logger.error(f"Error parsing abstract from {paper_url}: {e}")
        return None


def _scrape_volume(volume_id: str, fetch_abstracts: bool, max_workers: int) -> List[Dict]:
    html = fetch_page(f"{BASE_URL}/volumes/{volume_id}/")
    if not html:
        return []

    papers = _parse_volume_page(html, volume_id)
    logger.info(f"Found {len(papers)} papers in {volume_id}")

    if not fetch_abstracts:
        for p in papers:
            p["abstract"] = ""
        return papers

    def _worker(args):
        paper, i = args
        logger.info(f"  [{i+1}/{len(papers)}] {paper['title'][:60]}")
        paper["abstract"] = _fetch_abstract(paper["url"]) or ""
        return paper

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_worker, (p, i)): p for i, p in enumerate(papers)}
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


def grab_acl_papers(
    years: List[str],
    fetch_abstracts: bool = True,
    max_workers: int = 5,
) -> List[Dict]:
    """Scrape ACL Anthology papers for the given years.

    Saves one JSONL per volume: data/orig/{year}/{slug}.jsonl
    Returns all collected papers.
    """
    all_papers = []

    for year in years:
        if year not in CONFERENCES:
            logger.warning(f"No ACL conferences defined for {year}")
            continue

        volumes = CONFERENCES[year]
        logger.info(f"[ACL] Scraping {len(volumes)} volumes for {year}")

        for volume_id in volumes:
            papers = _scrape_volume(volume_id, fetch_abstracts, max_workers)
            slug = volume_id.split(".", 1)[1]       # "acl-long"
            save_conference_papers(papers, year, slug)
            all_papers.extend(papers)
            time.sleep(2)

    return all_papers
