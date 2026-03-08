"""
Tests d'intégration : vérifient le fonctionnement de bout en bout
du moteur de recherche sur le corpus d'exemple fourni.
"""

import os
import pytest

from app.indexer import build_index
from app.searcher import search


CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "corpus")


@pytest.fixture(scope="module")
def real_index():
    """Index construit sur le vrai corpus d'exemple."""
    return build_index(CORPUS_DIR)


class TestIntegration:
    def test_corpus_indexed(self, real_index):
        assert real_index.num_docs >= 4

    def test_search_alice(self, real_index):
        """Le mot 'Alice' doit retourner alice.txt en premier."""
        results = search("Alice lapin", real_index)
        assert len(results) > 0
        assert results[0]["title"] == "alice.txt"
        assert results[0]["score"] > 0

    def test_search_python(self, real_index):
        """'Python programmation' doit retourner python_intro.txt en premier."""
        results = search("Python programmation langage", real_index)
        assert len(results) > 0
        assert results[0]["title"] == "python_intro.txt"

    def test_search_chocolat(self, real_index):
        """'chocolat gâteau' doit retourner la recette en premier."""
        results = search("chocolat gateau recette", real_index)
        assert len(results) > 0
        assert results[0]["title"] == "recette_gateau.txt"

    def test_search_tfidf(self, real_index):
        """'intelligence artificielle' avec TF-IDF retourne le bon doc."""
        results = search("intelligence artificielle", real_index, algorithm="tfidf")
        assert len(results) > 0
        assert results[0]["title"] == "intelligence_artificielle.txt"

    def test_search_bm25(self, real_index):
        """'intelligence artificielle' avec BM25 retourne le bon doc."""
        results = search("intelligence artificielle", real_index, algorithm="bm25")
        assert len(results) > 0
        assert results[0]["title"] == "intelligence_artificielle.txt"

    def test_search_bm25_vs_tfidf(self, real_index):
        """BM25 et TF-IDF retournent le même top-1 pour une requête ciblée."""
        query = "index inversé recherche"
        r_bm25 = search(query, real_index, algorithm="bm25")
        r_tfidf = search(query, real_index, algorithm="tfidf")
        assert len(r_bm25) > 0
        assert len(r_tfidf) > 0
        assert r_bm25[0]["title"] == r_tfidf[0]["title"]

    def test_snippets_contain_context(self, real_index):
        """Les extraits contiennent bien des mots de la requête."""
        results = search("chocolat", real_index)
        if results:
            snippet = results[0]["snippet"].lower()
            assert "chocolat" in snippet or "..." in snippet

    def test_no_result_for_gibberish(self, real_index):
        results = search("xyzqwerty123456", real_index)
        assert results == []

    def test_multi_word_query(self, real_index):
        """Requête à plusieurs mots retourne des résultats cohérents."""
        results = search("machine learning deep learning neurones", real_index)
        assert len(results) > 0
        assert results[0]["title"] == "intelligence_artificielle.txt"

    def test_markdown_file_indexed(self, real_index):
        """Le fichier .md doit aussi être indexé."""
        results = search("BM25 TF-IDF index inversé", real_index)
        assert len(results) > 0
        assert results[0]["title"] == "recherche_information.md"
