"""Tests pour le module d'indexation."""

import os
import json
import tempfile
import pytest

from app.indexer import InvertedIndex, build_index, read_file


@pytest.fixture
def sample_corpus(tmp_path):
    """Crée un corpus temporaire avec quelques fichiers de test."""
    doc1 = tmp_path / "animaux.txt"
    doc1.write_text(
        "Le chat et le chien sont des animaux domestiques. "
        "Le chat aime dormir et le chien aime courir.",
        encoding="utf-8"
    )

    doc2 = tmp_path / "cuisine.txt"
    doc2.write_text(
        "La cuisine française est renommée dans le monde entier. "
        "Le chocolat et la vanille sont des ingrédients populaires.",
        encoding="utf-8"
    )

    doc3 = tmp_path / "python.txt"
    doc3.write_text(
        "Python est un langage de programmation. "
        "Python est utilisé pour le machine learning et la data science.",
        encoding="utf-8"
    )

    return tmp_path


@pytest.fixture
def sample_index(sample_corpus):
    """Construit un index à partir du corpus de test."""
    return build_index(str(sample_corpus))


class TestInvertedIndex:
    def test_add_document(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/path.txt", "Le chat mange la souris")
        assert idx.num_docs == 1
        assert 0 in idx.documents

    def test_term_frequency(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/path.txt", "chat chat chat chien")
        assert idx.get_term_frequency("chat", 0) == 3
        assert idx.get_term_frequency("chien", 0) == 1

    def test_document_frequency(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/doc1.txt", "chat chien")
        idx.add_document(1, "/fake/doc2.txt", "chat oiseau")
        assert idx.get_document_frequency("chat") == 2
        assert idx.get_document_frequency("chien") == 1
        assert idx.get_document_frequency("oiseau") == 1

    def test_unknown_term(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/path.txt", "chat chien")
        assert idx.get_document_frequency("elephant") == 0
        assert idx.get_term_frequency("elephant", 0) == 0

    def test_avg_doc_length(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/d1.txt", "un deux trois")
        idx.add_document(1, "/fake/d2.txt", "un deux trois quatre cinq")
        assert idx.avg_doc_length > 0

    def test_vocabulary(self):
        idx = InvertedIndex()
        idx.add_document(0, "/fake/path.txt", "python programmation algorithme")
        vocab = idx.get_vocabulary()
        assert "python" in vocab
        assert "programmation" in vocab
        assert "algorithme" in vocab


class TestBuildIndex:
    def test_build_from_directory(self, sample_index):
        assert sample_index.num_docs == 3
        assert len(sample_index.get_vocabulary()) > 0

    def test_documents_have_titles(self, sample_index):
        titles = [doc.title for doc in sample_index.documents.values()]
        assert "animaux.txt" in titles
        assert "cuisine.txt" in titles
        assert "python.txt" in titles

    def test_empty_directory(self, tmp_path):
        idx = build_index(str(tmp_path))
        assert idx.num_docs == 0

    def test_nonexistent_directory(self):
        with pytest.raises(FileNotFoundError):
            build_index("/chemin/inexistant/abc123")

    def test_extension_filter(self, tmp_path):
        (tmp_path / "test.txt").write_text("contenu texte", encoding="utf-8")
        (tmp_path / "test.md").write_text("contenu markdown", encoding="utf-8")

        idx = build_index(str(tmp_path), extensions={".txt"})
        assert idx.num_docs == 1

    def test_subdirectory_filter(self, tmp_path):
        sub = tmp_path / "sous_dossier"
        sub.mkdir()
        (sub / "fichier.txt").write_text("contenu sous-dossier", encoding="utf-8")
        (tmp_path / "racine.txt").write_text("contenu racine", encoding="utf-8")

        idx = build_index(str(tmp_path), subdirectory="sous_dossier")
        assert idx.num_docs == 1


class TestIndexPersistence:
    def test_save_and_load(self, sample_index, tmp_path):
        save_path = tmp_path / "index.json"
        sample_index.save(str(save_path))

        loaded = InvertedIndex.load(str(save_path))
        assert loaded.num_docs == sample_index.num_docs
        assert len(loaded.get_vocabulary()) > 0

    def test_saved_file_is_valid_json(self, sample_index, tmp_path):
        save_path = tmp_path / "index.json"
        sample_index.save(str(save_path))

        with open(save_path, "r") as f:
            data = json.load(f)

        assert "num_docs" in data
        assert "documents" in data
        assert "index" in data


class TestReadFile:
    def test_read_valid_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("contenu test", encoding="utf-8")
        assert read_file(str(f)) == "contenu test"

    def test_read_nonexistent_file(self):
        result = read_file("/chemin/inexistant/fichier.txt")
        assert result is None
