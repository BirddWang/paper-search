# ACL Conference Paper Scraper

A Python tool to scrape papers from ACL-type conferences (ACL, EMNLP, NAACL, EACL, CoNLL, etc.) from the ACL Anthology for years 2024-2025.

## Features

- Scrapes paper metadata from multiple ACL conferences
- Extracts paper titles, abstracts, conference names, and paper types
- Saves data in JSON format for easy processing
- Includes rate limiting to be respectful to the ACL Anthology server
- Saves intermediate results to prevent data loss

## Installation

```bash
# Install dependencies using pip
pip install -e .
```

## Usage

### Option 1: Full Scrape (with abstracts)

**Note:** With parallel processing (default 5 workers), this takes ~1-2 hours instead of several hours.

```bash
# Default: 5 parallel workers
python main.py

# Faster: 10 parallel workers (be respectful to the server)
python main.py --workers 10

# More conservative: 3 parallel workers
python main.py --workers 3
```

### Option 2: Fast Scrape (without abstracts)

Much faster - only fetches paper metadata:

```bash
python main.py --no-abstracts
```

### Option 3: Two-Step Process (Recommended)

1. First, do a fast scrape without abstracts:
```bash
python main.py --no-abstracts
```

2. Then add abstracts to specific papers or conferences as needed:
```bash
# Default: 5 parallel workers
python add_abstracts.py papers/papers_all.json

# Faster: 10 parallel workers
python add_abstracts.py papers/papers_all.json --workers 10
```

### Quick Test

Test the scraper with one conference only (ACL 2024 long papers):

```bash
python quick_test.py
```

### Output

The scraper will:
1. Fetch papers from ACL, EMNLP, NAACL, EACL, CoLING, and their findings tracks
2. Extract paper titles, abstracts, and metadata
3. Save results to `papers/papers_all.json`
4. Save intermediate results per year in `papers/papers_partial_YYYY.json`

## Output Format

The JSON file contains an array of paper objects with the following structure:

```json
[
  {
    "title": "Paper Title",
    "url": "https://aclanthology.org/...",
    "conference": "ACL 2024",
    "paper_type": "long",
    "conference_id": "2024.acl-long",
    "abstract": "Paper abstract text..."
  }
]
```

## Conferences Covered

- **ACL** (Association for Computational Linguistics)
- **EMNLP** (Empirical Methods in Natural Language Processing)
- **NAACL** (North American Chapter of the ACL)
- **EACL** (European Chapter of the ACL)
- **CoLING** (International Conference on Computational Linguistics)
- **Findings** tracks for the above conferences

## Paper Types

- `long`: Long papers (typically 8+ pages)
- `short`: Short papers (typically 4 pages)
- `main`: Main conference papers
- `findings`: Papers accepted to findings tracks

## Notes

- **Parallel Processing**: The scraper uses parallel workers (default 5) to fetch abstracts concurrently
- **Performance**: ~5-10x faster than sequential fetching (1-2 hours vs 5-8 hours for full scrape)
- **Workers**: Adjust with `--workers N` flag. Recommended: 5-10 workers. Don't go too high to be respectful to the server
- The scraper includes polite rate limiting (1-2 seconds between requests)
- 2026 conferences are not yet available in the ACL Anthology
- Intermediate results are saved after each conference to prevent data loss
- The scraper uses exponential backoff for failed requests
