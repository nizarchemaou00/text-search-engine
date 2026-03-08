# Moteur de Recherche Local

Un moteur de recherche local capable d'indexer des documents texte (`.txt`, `.md`, `.pdf`) et de permettre des recherches par mots-clés avec classement par pertinence. Le projet implémente manuellement un **index inversé** et les algorithmes **TF-IDF** et **BM25** pour le scoring des résultats.

## Fonctionnalités

- **Indexation de corpus** : parcourt un répertoire et construit un index inversé en mémoire
- **Recherche par mots-clés** : scoring TF-IDF et BM25 implémentés from scratch
- **Extraits contextuels** : affiche un passage du texte contenant les termes recherchés
- **Filtrage** : par extension de fichier, par sous-dossier, par date de modification
- **Interface CLI** : mode interactif (boucle de requêtes) ou mode batch (requête unique)
- **Interface web Flask** : formulaire de recherche avec page de résultats stylisée
- **Support PDF** : extraction du texte des fichiers PDF via PyPDF2
- **Export JSON** : résultats exportables dans un fichier JSON
- **Persistance de l'index** : sauvegarde et chargement de l'index en JSON
- **Tests automatisés** : 67 tests unitaires et d'intégration avec pytest

## Architecture du projet

```
moteur-de-recherche/
├── app/
│   ├── __init__.py
│   ├── text_processing.py    # Tokenisation, normalisation, stop words
│   ├── indexer.py             # Index inversé et parcours du corpus
│   ├── searcher.py            # Scoring TF-IDF / BM25 et extraits
│   └── web/
│       ├── __init__.py
│       ├── app.py             # Application Flask
│       └── templates/
│           ├── index.html     # Page d'accueil (formulaire)
│           └── results.html   # Page de résultats
├── cli.py                     # Interface en ligne de commande
├── corpus/                    # Fichiers d'exemple
│   ├── alice.txt
│   ├── python_intro.txt
│   ├── intelligence_artificielle.txt
│   ├── recette_gateau.txt
│   └── recherche_information.md
├── tests/
│   ├── test_text_processing.py
│   ├── test_indexer.py
│   ├── test_searcher.py
│   └── test_integration.py
├── requirements.txt
└── README.md
```

## Installation

```bash
# Cloner le dépôt
git clone <url-du-depot>
cd moteur-de-recherche

# Installer les dépendances
pip install -r requirements.txt
```

Dépendances : `flask`, `pytest`, `PyPDF2` (pour le support PDF).

## Utilisation

### Interface en ligne de commande (CLI)

**Mode interactif** — lance une boucle où vous pouvez taper plusieurs requêtes :

```bash
python3 cli.py corpus/
```

**Mode batch** — exécute une seule requête et affiche les résultats :

```bash
python3 cli.py corpus/ --query "intelligence artificielle"
```

**Options disponibles** :

| Option | Description | Défaut |
|--------|-------------|--------|
| `--query`, `-q` | Requête de recherche (mode non-interactif) | — |
| `--algorithm`, `-a` | Algorithme de scoring : `bm25` ou `tfidf` | `bm25` |
| `--top`, `-k` | Nombre max de résultats | `10` |
| `--ext` | Filtrer par extension (ex : `.txt`) | — |
| `--subdir` | Restreindre à un sous-dossier | — |
| `--pdf` | Inclure les fichiers PDF | non |
| `--export` | Exporter les résultats en JSON | — |

**Exemples** :

```bash
# Recherche avec TF-IDF, 5 résultats max
python3 cli.py corpus/ --query "machine learning" --algorithm tfidf --top 5

# Filtrer par extension et exporter
python3 cli.py corpus/ --query "python" --ext .txt --export resultats.json

# Inclure les PDF
python3 cli.py corpus/ --pdf --query "algorithme"
```

### Interface web (Flask)

```bash
python3 -m app.web.app --directory corpus/
```

Ouvrez ensuite `http://localhost:5000` dans votre navigateur. La page d'accueil propose un formulaire de recherche avec le choix de l'algorithme (BM25 ou TF-IDF).

Options :

```bash
python3 -m app.web.app --directory corpus/ --port 8080 --pdf
```

## Algorithmes implémentés

### TF-IDF (Term Frequency — Inverse Document Frequency)

Mesure la pertinence d'un terme pour un document dans un corpus :

```
TF(t, d) = nombre d'occurrences du terme t dans le document d
IDF(t)   = log(N / DF(t))
Score    = Σ TF(t, d) × IDF(t)   pour chaque terme t de la requête
```

- **TF** valorise les termes fréquents dans un document donné
- **IDF** pénalise les termes trop courants dans le corpus (mots peu discriminants)

### BM25 (Best Matching 25)

Amélioration de TF-IDF utilisée par défaut dans Elasticsearch et Apache Solr :

```
IDF(t)   = log((N - DF(t) + 0.5) / (DF(t) + 0.5) + 1)
Score    = Σ IDF(t) × (TF(t,d) × (k1 + 1)) / (TF(t,d) + k1 × (1 - b + b × |d| / avgdl))
```

Paramètres : `k1 = 1.5` (saturation du TF), `b = 0.75` (normalisation par la longueur).

BM25 introduit deux améliorations :
1. **Saturation du TF** : au-delà d'un certain nombre d'occurrences, le gain marginal diminue
2. **Normalisation par la longueur** : les documents plus longs ne sont pas artificiellement favorisés

## Traitement du texte

Le pipeline de prétraitement appliqué à l'indexation et aux requêtes :

1. **Normalisation** : mise en minuscule, suppression des accents (Unicode NFKD)
2. **Tokenisation** : extraction des mots d'au moins 2 caractères via regex
3. **Filtrage des stop words** : suppression des mots vides français et anglais (~120 mots)

## Exemples de requêtes et résultats

### Requête : `"intelligence artificielle machine learning"`

```
2 résultat(s) trouvé(s) [BM25]

#    Score      Document                          Extrait
──── ────────── ─────────────────────────────── ──────────────────────────────────────
1    7.6593     intelligence_artificielle.txt    L'intelligence artificielle : concepts
2    1.8374     python_intro.txt                 ...Science des données et intelligence...
```

### Requête : `"alice lapin"`

```
1 résultat(s) trouvé(s) [BM25]

#    Score      Document       Extrait
──── ────────── ────────────── ────────────────────────────────────────
1    5.3069     alice.txt      Alice au pays des merveilles Alice com...
```

### Requête : `"index inversé BM25 TF-IDF"`

```
1 résultat(s) trouvé(s) [BM25]

#    Score      Document                       Extrait
──── ────────── ────────────────────────────── ────────────────────────────────────────
1    5.8741     recherche_information.md        ...La recherche d'information...
```

## Tests

Le projet inclut **67 tests** couvrant toutes les fonctionnalités :

```bash
# Lancer tous les tests
python3 -m pytest tests/ -v

# Tests par module
python3 -m pytest tests/test_text_processing.py -v
python3 -m pytest tests/test_indexer.py -v
python3 -m pytest tests/test_searcher.py -v
python3 -m pytest tests/test_integration.py -v
```

Les tests couvrent :
- **Traitement de texte** : tokenisation, normalisation, stop words
- **Indexation** : construction de l'index, fréquences, persistance, filtrage
- **Recherche** : scoring TF-IDF et BM25, extraits, filtres, cas limites
- **Intégration** : recherches de bout en bout sur le corpus d'exemple

## Structure de l'index inversé

```
index = {
    "python":       {0: 5, 2: 1},     # doc_id → fréquence (TF)
    "algorithme":   {1: 3, 3: 2},
    "recherche":    {1: 2, 3: 4},
    ...
}

documents = {
    0: {title: "python_intro.txt", length: 245, path: "..."},
    1: {title: "recherche_information.md", length: 312, path: "..."},
    ...
}
```

## Technologies utilisées

- **Python 3** — langage principal
- **Flask** — interface web légère
- **PyPDF2** — extraction de texte depuis des PDF
- **pytest** — framework de tests automatisés
- **Algorithmes** : TF-IDF, BM25 implémentés manuellement (sans moteur existant)
