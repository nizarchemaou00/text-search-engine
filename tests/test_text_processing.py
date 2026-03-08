"""Tests pour le module de traitement de texte."""

import pytest
from app.text_processing import normalize, tokenize, remove_stop_words, process_text


class TestNormalize:
    def test_lowercase(self):
        assert normalize("HELLO World") == "hello world"

    def test_accents_removed(self):
        result = normalize("éàü café résumé")
        assert "e" in result
        assert "a" in result
        assert "cafe" in result
        assert "resume" in result

    def test_empty_string(self):
        assert normalize("") == ""


class TestTokenize:
    def test_basic_sentence(self):
        tokens = tokenize("Le chat mange la souris")
        assert "chat" in tokens
        assert "mange" in tokens
        assert "souris" in tokens

    def test_punctuation_removed(self):
        tokens = tokenize("Bonjour, comment allez-vous ?")
        assert "bonjour" in tokens
        assert "comment" in tokens
        assert "," not in tokens
        assert "?" not in tokens

    def test_short_words_filtered(self):
        tokens = tokenize("Je ai un a b c mot")
        assert "mot" in tokens
        for t in tokens:
            assert len(t) >= 2

    def test_numbers_included(self):
        tokens = tokenize("Python 3.11 est sorti en 2022")
        assert "python" in tokens
        assert "2022" in tokens

    def test_accented_text(self):
        tokens = tokenize("L'éléphant marche dans la forêt")
        assert "elephant" in tokens
        assert "marche" in tokens
        assert "foret" in tokens

    def test_empty_input(self):
        assert tokenize("") == []


class TestRemoveStopWords:
    def test_french_stop_words(self):
        tokens = ["le", "chat", "mange", "la", "souris"]
        result = remove_stop_words(tokens)
        assert "chat" in result
        assert "mange" in result
        assert "souris" in result
        assert "le" not in result
        assert "la" not in result

    def test_english_stop_words(self):
        tokens = ["the", "cat", "is", "on", "table"]
        result = remove_stop_words(tokens)
        assert "cat" in result
        assert "table" in result
        assert "the" not in result
        assert "is" not in result

    def test_no_stop_words(self):
        tokens = ["python", "algorithme", "recherche"]
        result = remove_stop_words(tokens)
        assert result == tokens


class TestProcessText:
    def test_full_pipeline(self):
        text = "Le moteur de recherche utilise un algorithme"
        result = process_text(text)
        assert "moteur" in result
        assert "recherche" in result
        assert "algorithme" in result
        assert "le" not in result
        assert "de" not in result

    def test_empty_text(self):
        assert process_text("") == []

    def test_only_stop_words(self):
        assert process_text("le la les de des") == []
