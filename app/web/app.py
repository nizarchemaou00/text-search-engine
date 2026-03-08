"""
Application web Flask pour le moteur de recherche local.

Lance un serveur web avec un formulaire de recherche et une page
de résultats avec scores de pertinence et extraits contextuels.

Usage :
    python -m app.web.app --directory corpus/
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from flask import Flask, render_template, request

from app.indexer import build_index
from app.searcher import search

app = Flask(__name__)
index = None
corpus_dir = ""


@app.route("/")
def home():
    return render_template("index.html", corpus=corpus_dir, num_docs=index.num_docs)


@app.route("/search")
def search_page():
    query = request.args.get("q", "").strip()
    algorithm = request.args.get("algo", "bm25")
    ext_filter = request.args.get("ext", "").strip() or None
    top_k = int(request.args.get("top", 10))

    if not query:
        return render_template(
            "results.html",
            query="",
            results=[],
            algorithm=algorithm,
            corpus=corpus_dir,
            num_docs=index.num_docs,
        )

    results = search(
        query, index,
        algorithm=algorithm,
        top_k=top_k,
        filter_ext=ext_filter,
    )

    return render_template(
        "results.html",
        query=query,
        results=results,
        algorithm=algorithm.upper(),
        corpus=corpus_dir,
        num_docs=index.num_docs,
    )


def main():
    global index, corpus_dir

    parser = argparse.ArgumentParser(description="Interface web du moteur de recherche")
    parser.add_argument("--directory", "-d", required=True, help="Répertoire du corpus")
    parser.add_argument("--port", "-p", type=int, default=5000, help="Port du serveur")
    parser.add_argument("--pdf", action="store_true", help="Inclure les PDF")
    args = parser.parse_args()

    corpus_dir = args.directory
    extensions = {".txt", ".md"}
    if args.pdf:
        extensions.add(".pdf")

    print(f"Indexation de '{corpus_dir}'...")
    index = build_index(corpus_dir, extensions=extensions)
    print(f"{index.num_docs} document(s) indexé(s).")

    app.run(debug=True, port=args.port)


if __name__ == "__main__":
    main()
