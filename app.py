import json
import logging
from pathlib import Path

from flask import Flask, render_template, request, jsonify

from search import DATA_FAISS, DEFAULT_MODEL, load_encoder, resolve_faiss_dirs, search_dirs

app = Flask(__name__)
logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 20

# Encoder is expensive to load — cache it after first use.
_encoder = None
_encoder_model = None


def _get_encoder():
    global _encoder, _encoder_model
    model_name = DEFAULT_MODEL
    # Read model name from the first available meta.json
    if DATA_FAISS.exists():
        for year_dir in sorted(DATA_FAISS.iterdir()):
            for conf_dir in sorted(year_dir.iterdir()) if year_dir.is_dir() else []:
                meta = conf_dir / "meta.json"
                if meta.exists():
                    with open(meta) as f:
                        model_name = json.load(f).get("model_name", model_name)
                    break
            else:
                continue
            break

    if _encoder is None or _encoder_model != model_name:
        _encoder = load_encoder(model_name)
        _encoder_model = model_name
    return _encoder


def _resolve_dirs(filter_params):
    """
    Resolve index dirs from a list of 'year:conf' filter strings.
    Empty list → all available indices.
    Unknown entries → warning, skipped.
    """
    if not filter_params:
        return resolve_faiss_dirs(None, None)

    dirs = []
    for item in filter_params:
        parts = item.split(":", 1)
        if len(parts) != 2:
            logger.warning(f"Invalid filter value '{item}', expected 'year:conf'")
            continue
        year, conf = parts
        d = DATA_FAISS / year / conf
        if d.is_dir():
            dirs.append(d)
        else:
            logger.warning(f"No index found for {year}/{conf}")
    return dirs


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/indices")
def api_indices():
    """Return available (year, conf) index pairs from data/faiss/."""
    indices = {}
    if DATA_FAISS.exists():
        for year_dir in sorted(DATA_FAISS.iterdir()):
            if not year_dir.is_dir():
                continue
            confs = sorted(d.name for d in year_dir.iterdir() if d.is_dir())
            if confs:
                indices[year_dir.name] = confs
    return jsonify(indices)


@app.route("/api/search")
def api_search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    # filter=2025:acl-long&filter=2024:aaai  (multi-value; empty → all)
    filter_params = request.args.getlist("filter")

    try:
        dirs = _resolve_dirs(filter_params)
        if not dirs:
            return jsonify({"query": query, "results": [], "count": 0})

        encoder = _get_encoder()
        raw = search_dirs(dirs, query, encoder, top_k=DEFAULT_TOP_K)

        results = []
        for score, paper in raw:
            paper.pop("_debug", None)
            results.append({
                "title": paper.get("title", "Untitled"),
                "url": paper.get("url", "#"),
                "conference": paper.get("conference", ""),
                "paper_type": paper.get("paper_type", ""),
                "abstract": paper.get("abstract", ""),
                "score": round(score, 4),
            })

        return jsonify({"query": query, "results": results, "count": len(results)})

    except Exception as e:
        logger.exception("Search error")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    if not DATA_FAISS.exists():
        print("Warning: data/faiss/ not found. Run: python search.py build --all")
    print("Starting Paper Search — http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
