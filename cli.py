#!/usr/bin/env python3
"""
Interface en ligne de commande pour le moteur de recherche local.

Usage :
    python cli.py <dossier_corpus> [options]

Exemples :
    python cli.py corpus/
    python cli.py corpus/ --query "intelligence artificielle"
    python cli.py corpus/ --algorithm tfidf --top 5
    python cli.py corpus/ --ext .txt --query "python" --export results.json
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.indexer import build_index
from app.searcher import search


def parse_args():
    parser = argparse.ArgumentParser(
        description="Moteur de recherche local sur documents texte",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  %(prog)s corpus/
  %(prog)s corpus/ --query "machine learning"
  %(prog)s corpus/ --algorithm tfidf --top 5
  %(prog)s corpus/ --query "python" --export results.json
        """
    )

    parser.add_argument(
        "directory",
        help="Répertoire contenant les fichiers à indexer"
    )
    parser.add_argument(
        "--query", "-q",
        help="Requête de recherche (mode non-interactif)"
    )
    parser.add_argument(
        "--algorithm", "-a",
        choices=["bm25", "tfidf"],
        default="bm25",
        help="Algorithme de scoring (défaut : bm25)"
    )
    parser.add_argument(
        "--top", "-k",
        type=int,
        default=10,
        help="Nombre max de résultats (défaut : 10)"
    )
    parser.add_argument(
        "--ext",
        help="Filtrer par extension (ex : .txt, .md)"
    )
    parser.add_argument(
        "--subdir",
        help="Restreindre la recherche à un sous-dossier"
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Inclure les fichiers PDF dans l'indexation"
    )
    parser.add_argument(
        "--export",
        help="Exporter les résultats dans un fichier (JSON)"
    )

    return parser.parse_args()


def print_banner():
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║   MOTEUR DE RECHERCHE LOCAL                 ║")
    print("  ║   Recherche par mots-clés avec TF-IDF/BM25  ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()


def print_results(results, algorithm):
    if not results:
        print("  Aucun résultat trouvé.\n")
        return

    algo_label = algorithm.upper()
    print(f"  {len(results)} résultat(s) trouvé(s) [{algo_label}]\n")
    print(f"  {'#':<4} {'Score':<10} {'Document':<30} Extrait")
    print(f"  {'─'*4} {'─'*10} {'─'*30} {'─'*40}")

    for i, r in enumerate(results, 1):
        score_str = f"{r['score']:.4f}"
        title = r["title"][:28]
        snippet_clean = r["snippet"].replace("\n", " ")[:60]
        print(f"  {i:<4} {score_str:<10} {title:<30} {snippet_clean}")

    print()


def export_results(results, filepath):
    export_data = []
    for r in results:
        export_data.append({
            "title": r["title"],
            "path": r["path"],
            "score": r["score"],
            "snippet": r["snippet"],
        })

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    print(f"  Résultats exportés dans '{filepath}'.\n")


def interactive_mode(index, algorithm, top_k, filter_ext, filter_subdir):
    """Boucle interactive : l'utilisateur tape des requêtes successives."""
    print("  Mode interactif — tapez votre requête (ou 'q' pour quitter)\n")

    while True:
        try:
            query = input("  > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Au revoir !\n")
            break

        if not query or query.lower() in ("q", "quit", "exit"):
            print("  Au revoir !\n")
            break

        results = search(
            query, index,
            algorithm=algorithm,
            top_k=top_k,
            filter_ext=filter_ext,
            filter_subdir=filter_subdir,
        )
        print_results(results, algorithm)


def main():
    args = parse_args()
    print_banner()

    extensions = {".txt", ".md"}
    if args.pdf:
        extensions.add(".pdf")

    print(f"  Indexation de '{args.directory}'...")
    index = build_index(
        args.directory,
        extensions=extensions,
        subdirectory=args.subdir,
    )
    print(f"  {index.num_docs} document(s) indexé(s).")
    print(f"  {len(index.get_vocabulary())} terme(s) uniques dans l'index.\n")

    if args.query:
        results = search(
            args.query, index,
            algorithm=args.algorithm,
            top_k=args.top,
            filter_ext=args.ext,
        )
        print_results(results, args.algorithm)

        if args.export:
            export_results(results, args.export)
    else:
        interactive_mode(
            index, args.algorithm, args.top, args.ext, args.subdir
        )


if __name__ == "__main__":
    main()
