"""
ACL Conference Paper Scraper

This script scrapes papers from ACL Anthology for major ACL-type conferences
(ACL, EMNLP, NAACL, EACL, CoNLL, etc.) from 2024-2025.

The scraped data is saved as JSON in the papers/ directory.
"""

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ACL Anthology base URL
BASE_URL = "https://aclanthology.org"

# ACL-type conferences to scrape
ACL_CONFERENCES = {
    "2024": [
        "2024.acl-long",
        "2024.acl-short",
        "2024.naacl-long",
        "2024.naacl-short",
        "2024.emnlp-main",
        "2024.findings-emnlp",
        "2024.findings-acl",
        "2024.findings-naacl",
        "2024.eacl-long",
        "2024.eacl-short",
        "2024.coling-main",
    ],
    "2025": [
        "2025.acl-long",
        "2025.acl-short",
        "2025.naacl-long",
        "2025.naacl-short",
        "2025.emnlp-main",
        "2025.findings-emnlp",
        "2025.findings-acl",
        "2025.findings-naacl",
        "2025.eacl-long",
        "2025.eacl-short",
        "2025.coling-main",
    ],
}


def fetch_page(url: str, max_retries: int = 3) -> Optional[str]:
    """Fetch a webpage with retry logic."""
    for attempt in range(max_retries):
        try:
            logger.info(f"Fetching: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.warning(f"Attempt {attempt + 1} failed for {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                logger.error(f"Failed to fetch {url} after {max_retries} attempts")
                return None


def parse_conference_page(html: str, conference_id: str) -> List[Dict[str, str]]:
    """Parse papers from a conference page."""
    soup = BeautifulSoup(html, 'lxml')
    papers = []
    
    # Find all paper entries - they're in <p> tags with class 'd-sm-flex align-items-stretch'
    paper_entries = soup.find_all('p', class_='d-sm-flex')
    
    for entry in paper_entries:
        try:
            # Extract paper title and link
            title_tag = entry.find('strong')
            if not title_tag:
                continue
            
            title_links = title_tag.find_all('a')
            if not title_links:
                continue
            
            # The first link is typically the paper link
            title_link = title_links[0]
            paper_title = title_link.get_text(strip=True)
            paper_url = urljoin(BASE_URL, title_link.get('href', ''))
            
            # Extract paper type from conference_id
            paper_type = "unknown"
            if "long" in conference_id:
                paper_type = "long"
            elif "short" in conference_id:
                paper_type = "short"
            elif "findings" in conference_id:
                paper_type = "findings"
            elif "main" in conference_id:
                paper_type = "main"
            
            # Extract conference name
            parts = conference_id.split('.')
            year = parts[0]
            conf_parts = parts[1].split('-')
            conference_name = conf_parts[0].upper()
            
            papers.append({
                'title': paper_title,
                'url': paper_url,
                'conference': f"{conference_name} {year}",
                'paper_type': paper_type,
                'conference_id': conference_id
            })
            
        except Exception as e:
            logger.warning(f"Error parsing paper entry: {e}")
            continue
    
    return papers


def fetch_paper_abstract(paper_url: str) -> Optional[str]:
    """Fetch the abstract from a paper's detail page."""
    html = fetch_page(paper_url)
    if not html:
        return None
    
    try:
        soup = BeautifulSoup(html, 'lxml')
        
        # Try to find abstract section
        abstract_section = soup.find('div', class_='acl-abstract')
        if abstract_section:
            abstract_text = abstract_section.get_text(strip=True)
            return abstract_text
        
        # Alternative: look for abstract in card body
        card_bodies = soup.find_all('div', class_='card-body')
        for card in card_bodies:
            heading = card.find('h5')
            if heading and 'abstract' in heading.get_text().lower():
                abstract_text = card.get_text(strip=True)
                # Remove the "Abstract" heading
                abstract_text = re.sub(r'^Abstract\s*', '', abstract_text, flags=re.IGNORECASE)
                return abstract_text
        
        logger.warning(f"No abstract found for {paper_url}")
        return None
        
    except Exception as e:
        logger.error(f"Error fetching abstract from {paper_url}: {e}")
        return None


def fetch_abstract_for_paper(paper: Dict[str, str], index: int, total: int) -> Dict[str, str]:
    """Helper function to fetch abstract for a single paper."""
    logger.info(f"Fetching abstract [{index+1}/{total}]: {paper['title'][:50]}...")
    abstract = fetch_paper_abstract(paper['url'])
    paper['abstract'] = abstract if abstract else ""
    return paper


def scrape_conference(conference_id: str, fetch_abstracts: bool = True, max_workers: int = 5) -> List[Dict[str, str]]:
    """Scrape all papers from a specific conference.
    
    Args:
        conference_id: Conference identifier (e.g., "2024.acl-long")
        fetch_abstracts: Whether to fetch paper abstracts
        max_workers: Number of parallel workers for fetching abstracts (default: 5)
    """
    logger.info(f"Scraping conference: {conference_id}")
    
    # Construct the conference page URL using /volumes/ endpoint
    conference_url = f"{BASE_URL}/volumes/{conference_id}/"
    
    html = fetch_page(conference_url)
    if not html:
        logger.warning(f"Could not fetch conference page: {conference_url}")
        return []
    
    papers = parse_conference_page(html, conference_id)
    logger.info(f"Found {len(papers)} papers in {conference_id}")
    
    if not fetch_abstracts:
        logger.info("Skipping abstract fetching (fetch_abstracts=False)")
        for paper in papers:
            paper['abstract'] = ""
        return papers
    
    # Fetch abstracts in parallel
    logger.info(f"Fetching abstracts using {max_workers} parallel workers...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_paper = {
            executor.submit(fetch_abstract_for_paper, paper, i, len(papers)): paper 
            for i, paper in enumerate(papers)
        }
        
        # Process completed tasks
        completed = 0
        for future in as_completed(future_to_paper):
            try:
                paper_with_abstract = future.result()
                completed += 1
                if completed % 50 == 0:
                    logger.info(f"Progress: {completed}/{len(papers)} abstracts fetched")
            except Exception as e:
                paper = future_to_paper[future]
                logger.error(f"Error fetching abstract for {paper['title'][:50]}: {e}")
                paper['abstract'] = ""
    
    logger.info(f"Completed fetching {len(papers)} abstracts")
    return papers


def scrape_all_conferences(years: List[str], fetch_abstracts: bool = True, max_workers: int = 5) -> List[Dict[str, str]]:
    """Scrape papers from all conferences for specified years.
    
    Args:
        years: List of years to scrape
        fetch_abstracts: Whether to fetch paper abstracts
        max_workers: Number of parallel workers for fetching abstracts (default: 5)
    """
    all_papers = []
    
    for year in years:
        if year not in ACL_CONFERENCES:
            logger.warning(f"No conferences defined for year {year}")
            continue
        
        conferences = ACL_CONFERENCES[year]
        logger.info(f"Scraping {len(conferences)} conferences for {year}")
        
        for conference_id in conferences:
            papers = scrape_conference(conference_id, fetch_abstracts=fetch_abstracts, max_workers=max_workers)
            all_papers.extend(papers)
            
            # Save intermediate results after each conference
            save_papers(all_papers, filename=f"papers_partial_{year}.json")
            
            # Rate limiting between conferences
            time.sleep(2)
    
    return all_papers


def save_papers(papers: List[Dict[str, str]], filename: str = "papers.json"):
    """Save papers to a JSON file."""
    output_dir = Path("papers")
    output_dir.mkdir(exist_ok=True)
    
    output_path = output_dir / filename
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {len(papers)} papers to {output_path}")


def main():
    """Main entry point for the scraper."""
    import sys
    
    logger.info("Starting ACL Conference Paper Scraper")
    
    # Check for --no-abstracts flag
    fetch_abstracts = "--no-abstracts" not in sys.argv
    
    # Check for --workers flag
    max_workers = 5  # default
    for i, arg in enumerate(sys.argv):
        if arg == "--workers" and i + 1 < len(sys.argv):
            try:
                max_workers = int(sys.argv[i + 1])
                logger.info(f"Using {max_workers} parallel workers")
            except ValueError:
                logger.warning(f"Invalid workers value: {sys.argv[i + 1]}, using default: 5")
    
    if not fetch_abstracts:
        logger.info("Running in fast mode (no abstracts)")
    
    # Scrape papers from 2024 and 2025
    years_to_scrape = ["2024", "2025"]
    
    all_papers = scrape_all_conferences(years_to_scrape, fetch_abstracts=fetch_abstracts, max_workers=max_workers)
    
    # Save final results
    save_papers(all_papers, filename="papers_all.json")
    
    logger.info(f"Scraping complete! Total papers collected: {len(all_papers)}")
    
    # Print summary statistics
    if all_papers:
        conferences = set(paper['conference'] for paper in all_papers)
        logger.info(f"Conferences covered: {sorted(conferences)}")
        
        paper_types = {}
        for paper in all_papers:
            ptype = paper.get('paper_type', 'unknown')
            paper_types[ptype] = paper_types.get(ptype, 0) + 1
        
        logger.info(f"Paper types: {paper_types}")


if __name__ == "__main__":
    main()

