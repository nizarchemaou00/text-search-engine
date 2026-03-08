"""Tests pour le module de recherche."""

import pytest

from app.indexer import InvertedIndex, build_index
from app.searcher import (
    score_tfidf, score_bm25, extract_snippet,
    highlight_terms, search,
)
from app.text_processing import process_text


@pytest.fixture
def corpus_dir(tmp_path):
    """Corpus de test avec des documents à thèmes distincts."""
    (tmp_path / "alice.txt").write_text(
        "Alice suivit le lapin blanc dans le terrier. "
        "Alice découvrit un monde merveilleux peuplé de créatures fantastiques. "
        "Le chat du Cheshire souriait dans les arbres.",
        encoding="utf-8"
    )

    (tmp_path / "python.txt").write_text(
        "Python est un langage de programmation très populaire. "
        "Python est utilisé en intelligence artificielle et en data science. "
        "Le machine learning utilise Python pour entraîner des modèles.",
        encoding="utf-8"
    )

    (tmp_path / "cuisine.txt").write_text(
        "Le gâteau au chocolat est un dessert classique français. "
        "La recette nécessite du chocolat noir, du beurre et des œufs. "
        "Le chocolat fond à basse température.",
        encoding="utf-8"
    )

    return tmp_path


@pytest.fixture
def index(corpus_dir):
    return build_index(str(corpus_dir))


class TestScoreTfIdf:
    def test_relevant_document_ranked_first(self, index):
        terms = process_text("python programmation")
        results = score_tfidf(terms, index)
        assert len(results) > 0
        top_doc_id = results[0][0]
        assert index.documents[top_doc_id].title == "python.txt"

    def test_no_results_for_unknown_term(self, index):
        terms = process_text("xyz12345inexistant")
        results = score_tfidf(terms, index)
        assert len(results) == 0

    def test_scores_are_positive(self, index):
        terms = process_text("chocolat")
        results = score_tfidf(terms, index)
        for _, score in results:
            assert score > 0

    def test_empty_query(self, index):
        results = score_tfidf([], index)
        assert results == []

    def test_empty_index(self):
        idx = InvertedIndex()
        results = score_tfidf(["test"], idx)
        assert results == []


class TestScoreBm25:
    def test_relevant_document_ranked_first(self, index):
        terms = process_text("alice lapin terrier")
        results = score_bm25(terms, index)
        assert len(results) > 0
        top_doc_id = results[0][0]
        assert index.documents[top_doc_id].title == "alice.txt"

    def test_chocolate_query(self, index):
        terms = process_text("chocolat gâteau dessert")
        results = score_bm25(terms, index)
        assert len(results) > 0
        top_doc_id = results[0][0]
        assert index.documents[top_doc_id].title == "cuisine.txt"

    def test_scores_decrease(self, index):
        terms = process_text("python")
        results = score_bm25(terms, index)
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i][1] >= results[i + 1][1]

    def test_custom_parameters(self, index):
        terms = process_text("python")
        r1 = score_bm25(terms, index, k1=1.2, b=0.5)
        r2 = score_bm25(terms, index, k1=2.0, b=0.9)
        assert len(r1) == len(r2)


class TestExtractSnippet:
    def test_snippet_contains_term(self):
        text = "Python est un langage de programmation populaire."
        snippet = extract_snippet(text, ["python"])
        assert "Python" in snippet or "python" in snippet.lower()

    def test_snippet_with_context(self):
        text = "A " * 50 + "Python est un langage" + " B" * 50
        snippet = extract_snippet(text, ["python"])
        assert "python" in snippet.lower()
        assert "..." in snippet

    def test_snippet_no_match(self):
        text = "Ceci est un texte sans le mot recherché."
        snippet = extract_snippet(text, ["xyz123"])
        assert len(snippet) > 0  # retourne le début du texte

    def test_empty_text(self):
        snippet = extract_snippet("", ["test"])
        assert snippet == "..."


class TestHighlightTerms:
    def test_terminal_highlight(self):
        terminal, html = highlight_terms("Python est super", ["python"])
        assert "\033[1;33m" in terminal
        assert "Python" in terminal

    def test_html_highlight(self):
        terminal, html = highlight_terms("Python est super", ["python"])
        assert "<mark>" in html
        assert "Python" in html

    def test_no_match(self):
        terminal, html = highlight_terms("Aucun mot ici", ["xyz"])
        assert terminal == "Aucun mot ici"
        assert html == "Aucun mot ici"


class TestSearch:
    def test_basic_search(self, index):
        results = search("python", index)
        assert len(results) > 0
        assert results[0]["title"] == "python.txt"

    def test_search_returns_snippets(self, index):
        results = search("alice", index)
        assert len(results) > 0
        assert "snippet" in results[0]
        assert "snippet_html" in results[0]

    def test_search_with_tfidf(self, index):
        results = search("chocolat", index, algorithm="tfidf")
        assert len(results) > 0
        assert results[0]["title"] == "cuisine.txt"

    def test_search_with_bm25(self, index):
        results = search("chocolat", index, algorithm="bm25")
        assert len(results) > 0
        assert results[0]["title"] == "cuisine.txt"

    def test_top_k_limit(self, index):
        results = search("python", index, top_k=1)
        assert len(results) <= 1

    def test_filter_extension(self, index):
        results = search("python", index, filter_ext=".md")
        assert len(results) == 0  # aucun .md dans le corpus de test

    def test_empty_query(self, index):
        results = search("", index)
        assert results == []

    def test_unknown_words(self, index):
        results = search("xyzabc123456", index)
        assert results == []

    def test_result_fields(self, index):
        results = search("python", index)
        if results:
            r = results[0]
            assert "doc_id" in r
            assert "title" in r
            assert "path" in r
            assert "score" in r
            assert "snippet" in r
            assert "snippet_html" in r
            assert isinstance(r["score"], float)
