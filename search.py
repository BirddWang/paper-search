"""
Hybrid BM25 + dense search over conference paper indices.

Directory layout
----------------
data/orig/{year}/{conf}.jsonl          ← raw papers
data/faiss/{year}/{conf}/              ← built index
    papers.pkl
    bm25.pkl
    faiss.index
    meta.json                          ← {count, model_name, dim}

Build
-----
# Build all conferences found in data/orig/
python search.py build --all

# Build a single conference/year
python search.py build --year 2025 --conf aaai
python search.py build --year 2024 --conf acl-long

Search
------
# Search everything
python search.py search --q "retrieval augmented generation"

# Filter by year and/or conference (prefix/exact match on slug)
python search.py search --q "..." --years 2024 2025 --confs aaai acl-long emnlp
"""

import argparse
import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATA_ORIG = Path("data/orig")
DATA_FAISS = Path("data/faiss")


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    return [t for t in tokens if t]


def normalize_text(x: str) -> str:
    return re.sub(r"\s+", " ", (x or "")).strip()


# ---------------------------------------------------------------------------
# Resolve helpers  (orig files  ↔  faiss dirs)
# ---------------------------------------------------------------------------

def _conf_family(slug: str) -> str:
    """
    Strip trailing volume suffix so aaai-624 → aaai, acl-long → acl-long.
    Only digits after the last hyphen count as a volume number.
    """
    return re.sub(r"-\d+$", "", slug)


def resolve_orig_files(year: str, conf: str) -> List[Path]:
    """
    Return JSONL file(s) for a logical conference name.

    Exact match:   data/orig/2024/acl-long.jsonl  → [that file]
    Volume glob:   data/orig/2025/aaai-*.jsonl     → [all 28 files]
    """
    year_dir = DATA_ORIG / year
    exact = year_dir / f"{conf}.jsonl"
    if exact.exists():
        return [exact]
    files = sorted(year_dir.glob(f"{conf}-*.jsonl"))
    return files


def available_confs(year_dir: Path) -> List[str]:
    """Return distinct logical conference names under a year directory."""
    seen, result = set(), []
    for f in sorted(year_dir.glob("*.jsonl")):
        family = _conf_family(f.stem)
        if family not in seen:
            seen.add(family)
            result.append(family)
    return result


def resolve_faiss_dirs(
    years: Optional[List[str]],
    confs: Optional[List[str]],
) -> List[Path]:
    """
    Return all index directories matching the given year/conf filters.

    - None means "all available"
    - conf values are matched by prefix against available index dir names
      (e.g. "emnlp" matches "emnlp-main"; "acl" matches "acl-long", "acl-short")
    - Missing entries produce a warning and are skipped (never an error)
    """
    if not DATA_FAISS.exists():
        logger.warning("data/faiss/ does not exist — run 'build --all' first")
        return []

    year_dirs = (
        [DATA_FAISS / y for y in years]
        if years
        else sorted(p for p in DATA_FAISS.iterdir() if p.is_dir())
    )

    dirs: List[Path] = []
    for year_dir in year_dirs:
        if not year_dir.exists():
            logger.warning(f"No index directory for year '{year_dir.name}'")
            continue

        available = {d.name: d for d in year_dir.iterdir() if d.is_dir()}

        if confs is None:
            dirs.extend(available.values())
            continue

        for conf in confs:
            # Try exact match first, then prefix match
            if conf in available:
                dirs.append(available[conf])
            else:
                matched = [d for name, d in available.items() if name.startswith(conf)]
                if matched:
                    dirs.extend(matched)
                else:
                    logger.warning(
                        f"No index for '{conf}' in year {year_dir.name} "
                        f"(available: {sorted(available)})"
                    )

    return dirs


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def _build_from_papers(
    papers: List[Dict],
    out_dir: Path,
    model_name: str,
    batch_size: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    abstracts = [normalize_text(p.get("abstract", "")) for p in papers]
    tokenized = [simple_tokenize(a) for a in abstracts]

    bm25 = BM25Okapi(tokenized)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    encoder.to(device)

    embs = []
    n_batches = (len(abstracts) + batch_size - 1) // batch_size
    for i in range(0, len(abstracts), batch_size):
        batch = abstracts[i : i + batch_size]
        logger.info(f"  Embedding batch {i // batch_size + 1}/{n_batches}")
        vec = encoder.encode_text(texts=batch, task="retrieval", prompt_name="passage")
        vec = _to_numpy(vec).astype(np.float32)
        vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        embs.append(vec)
    embs = np.vstack(embs)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    with open(out_dir / "papers.pkl", "wb") as f:
        pickle.dump(papers, f)
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"count": len(papers), "model_name": model_name, "dim": dim}, f, indent=2)

    logger.info(f"[OK] {len(papers)} papers → {out_dir}")


def build_index(year: str, conf: str, model_name: str, batch_size: int) -> None:
    """Build index for one logical conference (merges multi-volume sources like aaai-*)."""
    files = resolve_orig_files(year, conf)
    if not files:
        logger.warning(f"No source data for {year}/{conf} — skipping")
        return

    papers: List[Dict] = []
    for f in files:
        papers.extend(read_jsonl(f))

    if not papers:
        logger.warning(f"No papers found for {year}/{conf} (files exist but are empty) — skipping")
        return

    logger.info(f"Building {year}/{conf}: {len(papers)} papers from {len(files)} file(s)")
    _build_from_papers(papers, DATA_FAISS / year / conf, model_name, batch_size)


def build_all(model_name: str, batch_size: int) -> None:
    """Build indices for every logical conference found under data/orig/."""
    if not DATA_ORIG.exists():
        logger.error("data/orig/ not found")
        return
    for year_dir in sorted(DATA_ORIG.iterdir()):
        if not year_dir.is_dir():
            continue
        for conf in available_confs(year_dir):
            build_index(year_dir.name, conf, model_name, batch_size)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _to_numpy(vec) -> np.ndarray:
    if isinstance(vec, list):
        vec = [v.detach().cpu().numpy() if hasattr(v, "detach") else np.array(v) for v in vec]
        return np.array(vec)
    if hasattr(vec, "detach"):
        return vec.detach().cpu().numpy()
    return np.array(vec)


def load_encoder(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    encoder.to(device)
    return encoder


def _load_index(index_dir: Path):
    with open(index_dir / "papers.pkl", "rb") as f:
        papers = pickle.load(f)
    with open(index_dir / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
    with open(index_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return papers, bm25, faiss_index, meta


def _fuse(bm25_scores: np.ndarray, dense_scores: np.ndarray, w_bm25: float, w_dense: float) -> np.ndarray:
    def minmax(x):
        x = x.astype(np.float32)
        mn, mx = float(x.min()), float(x.max())
        return np.zeros_like(x) if mx - mn < 1e-8 else (x - mn) / (mx - mn)
    return w_bm25 * minmax(bm25_scores) + w_dense * minmax(dense_scores)


def _search_one_dir(
    index_dir: Path,
    query: str,
    encoder,
    top_k: int,
    dense_k: int,
    w_bm25: float,
    w_dense: float,
) -> List[Tuple[float, Dict]]:
    papers, bm25, faiss_index, _ = _load_index(index_dir)

    q_tokens = simple_tokenize(query)
    bm25_scores = np.array(bm25.get_scores(q_tokens), dtype=np.float32)

    q_vec = encoder.encode_text(texts=[query], task="retrieval", prompt_name="query")
    q_vec = _to_numpy(q_vec).astype(np.float32)
    q_vec = q_vec / np.linalg.norm(q_vec, axis=1, keepdims=True)

    k = min(dense_k, len(papers))
    dense_scores_raw, dense_ids = faiss_index.search(q_vec, k=k)
    dense_all = np.zeros(len(papers), dtype=np.float32)
    dense_all[dense_ids[0]] = dense_scores_raw[0]

    fused = _fuse(bm25_scores, dense_all, w_bm25, w_dense)
    top_idx = np.argsort(-fused)[:top_k]

    results = []
    for idx in top_idx:
        p = papers[int(idx)]
        results.append((
            float(fused[idx]),
            {
                "title": p.get("title"),
                "url": p.get("url"),
                "conference": p.get("conference"),
                "paper_type": p.get("paper_type"),
                "volume_id": p.get("volume_id"),
                "abstract": p.get("abstract"),
                "_debug": {
                    "bm25": float(bm25_scores[idx]),
                    "dense": float(dense_all[idx]),
                    "index": index_dir.name,
                },
            },
        ))
    return results


DEFAULT_MODEL = "jinaai/jina-embeddings-v4"


def search_dirs(
    dirs: List[Path],
    query: str,
    encoder,
    top_k: int = 10,
    dense_k: int = 200,
    w_bm25: float = 0.45,
    w_dense: float = 0.55,
) -> List[Tuple[float, Dict]]:
    """Search across explicit index directories using a pre-loaded encoder."""
    all_results: List[Tuple[float, Dict]] = []
    for d in dirs:
        results = _search_one_dir(d, query, encoder, top_k, dense_k, w_bm25, w_dense)
        all_results.extend(results)
    all_results.sort(key=lambda x: x[0], reverse=True)
    return all_results[:top_k]


def search(
    query: str,
    years: Optional[List[str]] = None,
    confs: Optional[List[str]] = None,
    top_k: int = 10,
    dense_k: int = 200,
    w_bm25: float = 0.45,
    w_dense: float = 0.55,
    model_name: str = DEFAULT_MODEL,
) -> List[Tuple[float, Dict]]:
    """Resolve dirs from year/conf filters, load encoder, and search. (CLI wrapper)"""
    dirs = resolve_faiss_dirs(years, confs)
    if not dirs:
        logger.error("No index directories found — nothing to search")
        return []

    for d in dirs:
        meta_path = d / "meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                model_name = json.load(f).get("model_name", model_name)
            break

    logger.info(f"Searching {len(dirs)} index(es)")
    encoder = load_encoder(model_name)
    return search_dirs(dirs, query, encoder, top_k, dense_k, w_bm25, w_dense)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build or search paper indices")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # build subcommand
    b = sub.add_parser("build", help="Build FAISS + BM25 indices")
    b_target = b.add_mutually_exclusive_group(required=True)
    b_target.add_argument("--all", action="store_true", help="Build all conferences")
    b_target.add_argument("--year", help="Year to build (requires --conf)")
    b.add_argument("--conf", help="Conference slug to build (e.g. acl-long, aaai)")
    b.add_argument("--model", default="jinaai/jina-embeddings-v4")
    b.add_argument("--batch-size", type=int, default=128)

    # search subcommand
    s = sub.add_parser("search", help="Search papers")
    s.add_argument("--q", required=True, help="Query string")
    s.add_argument("--years", nargs="+", help="Years to search (default: all)")
    s.add_argument("--confs", nargs="+", help="Conference slugs to search (default: all)")
    s.add_argument("--topk", type=int, default=10)
    s.add_argument("--dense-k", type=int, default=200)
    s.add_argument("--w-bm25", type=float, default=0.45)
    s.add_argument("--w-dense", type=float, default=0.55)

    args = ap.parse_args()

    if args.cmd == "build":
        if args.all:
            build_all(model_name=args.model, batch_size=args.batch_size)
        else:
            if not args.conf:
                ap.error("--conf is required when --year is specified")
            build_index(
                year=args.year,
                conf=args.conf,
                model_name=args.model,
                batch_size=args.batch_size,
            )

    elif args.cmd == "search":
        results = search(
            query=args.q,
            years=args.years,
            confs=args.confs,
            top_k=args.topk,
            dense_k=args.dense_k,
            w_bm25=args.w_bm25,
            w_dense=args.w_dense,
        )
        for rank, (score, item) in enumerate(results, 1):
            dbg = item.pop("_debug")
            print("=" * 80)
            print(f"#{rank}  score={score:.4f}  bm25={dbg['bm25']:.4f}  dense={dbg['dense']:.4f}  [{dbg['index']}]")
            print(item["title"])
            print(f"{item.get('conference', '')}  {item.get('paper_type', '')}  {item.get('url', '')}")
            abs_text = normalize_text(item.get("abstract", ""))
            print("abstract:", abs_text[:500] + ("..." if len(abs_text) > 500 else ""))


if __name__ == "__main__":
    main()
