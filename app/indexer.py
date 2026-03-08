"""
Module d'indexation.

Parcourt un répertoire de fichiers texte (.txt, .md, éventuellement .pdf),
construit un index inversé en mémoire et conserve les métadonnées de
chaque document (longueur, chemin, date de modification).
"""

import os
import json
import math
from pathlib import Path
from collections import defaultdict

from app.text_processing import process_text, tokenize

SUPPORTED_TEXT_EXT = {".txt", ".md"}


def read_file(filepath):
    """Lit un fichier texte en UTF-8. Retourne le contenu brut ou None."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except (OSError, IOError):
        return None


def read_pdf(filepath):
    """Extrait le texte d'un PDF via PyPDF2. Retourne le contenu ou None."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(filepath)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    except Exception:
        return None


class DocumentInfo:
    """Métadonnées d'un document indexé."""

    def __init__(self, doc_id, path, title, length, modified):
        self.doc_id = doc_id
        self.path = path
        self.title = title
        self.length = length      # nombre total de tokens
        self.modified = modified  # timestamp de dernière modification
        self.raw_text = ""        # texte brut conservé pour les extraits

    def to_dict(self):
        return {
            "doc_id": self.doc_id,
            "path": self.path,
            "title": self.title,
            "length": self.length,
            "modified": self.modified,
        }


class InvertedIndex:
    """
    Index inversé : pour chaque terme, stocke la liste des documents
    qui le contiennent avec la fréquence d'apparition (TF brut).

    Structure interne :
        index[terme] = {doc_id: tf, ...}

    Stocke aussi les métadonnées de chaque document (longueur, etc.)
    pour le calcul des scores TF-IDF / BM25.
    """

    def __init__(self):
        self.index = defaultdict(dict)   # terme -> {doc_id: tf}
        self.documents = {}              # doc_id -> DocumentInfo
        self.num_docs = 0
        self.avg_doc_length = 0.0
        self._total_length = 0

    def add_document(self, doc_id, path, raw_text):
        """Indexe un document : tokenise, calcule les TF, et met à jour l'index."""
        tokens = process_text(raw_text)
        all_tokens = tokenize(raw_text)  # version avec stop words pour la longueur

        doc_length = len(all_tokens)
        mod_time = os.path.getmtime(path) if os.path.exists(path) else 0
        title = Path(path).name

        doc_info = DocumentInfo(doc_id, str(path), title, doc_length, mod_time)
        doc_info.raw_text = raw_text
        self.documents[doc_id] = doc_info

        tf_counts = defaultdict(int)
        for token in tokens:
            tf_counts[token] += 1

        for term, count in tf_counts.items():
            self.index[term][doc_id] = count

        self._total_length += doc_length
        self.num_docs += 1
        self.avg_doc_length = self._total_length / self.num_docs

    def get_document_frequency(self, term):
        """Retourne le nombre de documents contenant le terme (DF)."""
        return len(self.index.get(term, {}))

    def get_term_frequency(self, term, doc_id):
        """Retourne la fréquence brute du terme dans le document."""
        return self.index.get(term, {}).get(doc_id, 0)

    def get_documents_for_term(self, term):
        """Retourne le dict {doc_id: tf} pour un terme donné."""
        return self.index.get(term, {})

    def get_vocabulary(self):
        """Retourne l'ensemble de tous les termes indexés."""
        return set(self.index.keys())

    def save(self, filepath):
        """Sauvegarde l'index sur disque en JSON."""
        data = {
            "num_docs": self.num_docs,
            "avg_doc_length": self.avg_doc_length,
            "documents": {
                did: doc.to_dict() for did, doc in self.documents.items()
            },
            "index": dict(self.index),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath):
        """Charge un index depuis un fichier JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        idx = cls()
        idx.num_docs = data["num_docs"]
        idx.avg_doc_length = data["avg_doc_length"]
        for did_str, doc_dict in data["documents"].items():
            did = int(did_str)
            doc = DocumentInfo(
                did, doc_dict["path"], doc_dict["title"],
                doc_dict["length"], doc_dict["modified"]
            )
            idx.documents[did] = doc
        for term, postings in data["index"].items():
            idx.index[term] = {int(k): v for k, v in postings.items()}
        idx._total_length = sum(d.length for d in idx.documents.values())
        return idx


def build_index(directory, extensions=None, subdirectory=None):
    """
    Parcourt un répertoire et indexe tous les fichiers correspondants.

    Args:
        directory: chemin du dossier racine du corpus.
        extensions: set d'extensions autorisées (ex: {'.txt', '.md'}).
                    Par défaut : .txt et .md.
        subdirectory: sous-dossier optionnel pour restreindre l'indexation.

    Returns:
        InvertedIndex contenant tous les documents.
    """
    if extensions is None:
        extensions = SUPPORTED_TEXT_EXT.copy()

    target = Path(directory)
    if subdirectory:
        target = target / subdirectory

    if not target.exists():
        raise FileNotFoundError(f"Le répertoire '{target}' n'existe pas.")

    idx = InvertedIndex()
    doc_id = 0

    for root, _, files in os.walk(target):
        for filename in sorted(files):
            filepath = Path(root) / filename
            ext = filepath.suffix.lower()

            if ext in extensions:
                content = read_file(filepath)
            elif ext == ".pdf" and ".pdf" in extensions:
                content = read_pdf(filepath)
            else:
                continue

            if content and content.strip():
                idx.add_document(doc_id, str(filepath), content)
                doc_id += 1

    if idx.num_docs == 0:
        print(f"Attention : aucun document trouvé dans '{target}'.")

    return idx
