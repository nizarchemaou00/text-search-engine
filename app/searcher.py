"""
Module de recherche.

Implémente les algorithmes TF-IDF et BM25 pour calculer la pertinence
des documents par rapport à une requête, et l'extraction d'extraits
contextuels (snippets).
"""

import math
import re
import os
from collections import defaultdict

from app.text_processing import process_text, normalize


# --- Scoring TF-IDF ---

def score_tfidf(query_terms, index):
    """
    Calcule le score TF-IDF pour chaque document contenant au moins
    un terme de la requête.

    Formule :
        TF(t,d) = nombre d'occurrences du terme t dans d
        IDF(t)  = log(N / DF(t))
        Score(d, q) = somme sur chaque terme t de la requête de TF(t,d) * IDF(t)

    Args:
        query_terms: liste de termes déjà traités (tokenisés, filtrés).
        index: InvertedIndex.

    Returns:
        Liste de (doc_id, score) triée par score décroissant.
    """
    scores = defaultdict(float)
    n = index.num_docs

    if n == 0:
        return []

    for term in query_terms:
        df = index.get_document_frequency(term)
        if df == 0:
            continue

        idf = math.log(n / df)
        postings = index.get_documents_for_term(term)

        for doc_id, tf in postings.items():
            scores[doc_id] += tf * idf

    results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return results


# --- Scoring BM25 ---

def score_bm25(query_terms, index, k1=1.5, b=0.75):
    """
    Calcule le score BM25 pour chaque document contenant au moins
    un terme de la requête.

    Formule :
        IDF(t) = log((N - DF(t) + 0.5) / (DF(t) + 0.5) + 1)
        Score(d, q) = somme de IDF(t) * (TF(t,d) * (k1 + 1))
                                       / (TF(t,d) + k1 * (1 - b + b * |d| / avgdl))

    Paramètres BM25 classiques :
        k1 = 1.5  (contrôle la saturation du TF)
        b  = 0.75 (contrôle la normalisation par la longueur du document)

    Args:
        query_terms: liste de termes traités.
        index: InvertedIndex.
        k1, b: paramètres BM25.

    Returns:
        Liste de (doc_id, score) triée par score décroissant.
    """
    scores = defaultdict(float)
    n = index.num_docs
    avgdl = index.avg_doc_length

    if n == 0 or avgdl == 0:
        return []

    for term in query_terms:
        df = index.get_document_frequency(term)
        if df == 0:
            continue

        idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
        postings = index.get_documents_for_term(term)

        for doc_id, tf in postings.items():
            doc_len = index.documents[doc_id].length
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avgdl)
            scores[doc_id] += idf * (numerator / denominator)

    results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return results


# --- Extraction d'extraits contextuels ---

def extract_snippet(raw_text, query_terms, window=40):
    """
    Extrait un passage du texte contenant les termes de la requête
    avec quelques mots de contexte autour.

    Args:
        raw_text: texte brut du document.
        query_terms: termes recherchés (normalisés).
        window: nombre de caractères de contexte de chaque côté.

    Returns:
        Chaîne contenant l'extrait avec les termes mis en évidence
        entre crochets, ou les premiers caractères du document si
        aucun terme n'est trouvé.
    """
    text_lower = normalize(raw_text)
    best_pos = -1
    best_term = ""

    for term in query_terms:
        pos = text_lower.find(term)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
            best_term = term

    if best_pos == -1:
        return raw_text[:150].strip() + "..."

    start = max(0, best_pos - window)
    end = min(len(raw_text), best_pos + len(best_term) + window)

    snippet = raw_text[start:end].strip()
    snippet = re.sub(r"\s+", " ", snippet)

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(raw_text) else ""

    return f"{prefix}{snippet}{suffix}"


def highlight_terms(snippet, query_terms):
    """
    Met en évidence les termes de la requête dans un extrait
    en les entourant de **marqueurs** (pour le terminal) ou
    de balises <mark> (pour le web).

    Retourne (terminal_version, html_version).
    """
    terminal = snippet
    html = snippet

    for term in query_terms:
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        terminal = pattern.sub(lambda m: f"\033[1;33m{m.group()}\033[0m", terminal)
        html = pattern.sub(lambda m: f"<mark>{m.group()}</mark>", html)

    return terminal, html


# --- Recherche principale ---

def search(query, index, algorithm="bm25", top_k=10, filter_ext=None,
           filter_subdir=None, filter_after=None):
    """
    Effectue une recherche sur l'index.

    Args:
        query: chaîne de recherche saisie par l'utilisateur.
        index: InvertedIndex.
        algorithm: "tfidf" ou "bm25".
        top_k: nombre max de résultats à retourner.
        filter_ext: filtrer par extension (ex: ".txt").
        filter_subdir: filtrer par sous-dossier.
        filter_after: filtrer les fichiers modifiés après ce timestamp.

    Returns:
        Liste de dicts avec les clés :
            doc_id, title, path, score, snippet, snippet_html
    """
    query_terms = process_text(query)

    if not query_terms:
        return []

    if algorithm == "tfidf":
        raw_results = score_tfidf(query_terms, index)
    else:
        raw_results = score_bm25(query_terms, index)

    results = []
    for doc_id, score in raw_results:
        doc = index.documents[doc_id]

        if filter_ext and not doc.path.endswith(filter_ext):
            continue
        if filter_subdir and filter_subdir not in doc.path:
            continue
        if filter_after and doc.modified < filter_after:
            continue

        snippet = extract_snippet(doc.raw_text, query_terms)
        terminal_snip, html_snip = highlight_terms(snippet, query_terms)

        results.append({
            "doc_id": doc_id,
            "title": doc.title,
            "path": doc.path,
            "score": round(score, 4),
            "snippet": terminal_snip,
            "snippet_html": html_snip,
        })

        if len(results) >= top_k:
            break

    return results
