"""
Module de traitement de texte.

Gère la tokenisation, la normalisation (mise en minuscule, suppression
de la ponctuation) et le filtrage des mots vides (stop words).
"""

import re
import unicodedata

STOP_WORDS_FR = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "au",
    "aux", "ce", "ces", "que", "qui", "ne", "pas", "par", "pour", "sur",
    "avec", "dans", "est", "sont", "son", "ses", "sa", "se", "ou", "mais",
    "il", "elle", "nous", "vous", "ils", "elles", "on", "je", "tu", "me",
    "te", "lui", "leur", "mon", "ton", "ma", "ta", "nos", "vos", "cette",
    "tout", "tous", "toute", "toutes", "plus", "moins", "très", "bien",
    "aussi", "comme", "même", "autre", "fait", "être", "avoir", "faire",
    "dit", "peut", "cela", "dont", "sans", "vers", "chez", "entre",
    "sous", "car", "donc", "ni", "si", "quand", "alors", "après",
    "avant", "depuis", "encore", "ici", "là", "où",
}

STOP_WORDS_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "is", "it", "as", "be", "was", "are", "been",
    "has", "had", "have", "do", "does", "did", "will", "can", "may",
    "not", "no", "so", "if", "he", "she", "we", "you", "they", "this",
    "that", "from", "up", "out", "all", "its", "my", "his", "her", "our",
    "your", "their", "what", "which", "who", "whom", "how", "when",
    "where", "why", "than", "then", "into", "also", "just", "about",
    "each", "more", "some", "any", "very", "own", "such", "only",
    "other", "would", "could", "should", "there", "here",
}

STOP_WORDS = STOP_WORDS_FR | STOP_WORDS_EN


def normalize(text):
    """Met en minuscule et retire les accents pour uniformiser le texte."""
    text = text.lower()
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokenize(text):
    """
    Découpe le texte en tokens (mots) en supprimant la ponctuation
    et les caractères spéciaux. Garde uniquement les mots d'au moins
    2 caractères.
    """
    text = normalize(text)
    tokens = re.findall(r"[a-z0-9]{2,}", text)
    return tokens


def remove_stop_words(tokens):
    """Filtre les mots vides (stop words) français et anglais."""
    return [t for t in tokens if t not in STOP_WORDS]


def process_text(text):
    """Pipeline complet : tokenisation + suppression des stop words."""
    return remove_stop_words(tokenize(text))
