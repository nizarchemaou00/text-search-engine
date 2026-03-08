# La recherche d'information

## Introduction

La recherche d'information (RI) est la science qui étudie comment trouver
des documents pertinents dans une large collection en réponse à un besoin
d'information exprimé sous forme de requête.

## Index inversé

Un index inversé est la structure de données fondamentale utilisée par les
moteurs de recherche. Pour chaque terme du vocabulaire, il maintient une
liste des documents dans lesquels ce terme apparaît, accompagnée de la
fréquence d'apparition.

Exemple :
- "algorithme" → {doc1: 3, doc5: 1}
- "recherche" → {doc1: 2, doc2: 5, doc3: 1}

Cette structure permet de répondre rapidement à une requête en identifiant
les documents contenant les termes recherchés sans parcourir l'intégralité
du corpus.

## TF-IDF

TF-IDF (Term Frequency - Inverse Document Frequency) est l'une des méthodes
de pondération les plus utilisées en recherche d'information.

**Term Frequency (TF)** : mesure la fréquence d'un terme dans un document.
Un terme qui apparaît souvent dans un document est probablement important
pour ce document.

**Inverse Document Frequency (IDF)** : mesure la rareté d'un terme dans
le corpus. Un terme qui apparaît dans peu de documents a un pouvoir
discriminant plus élevé.

La formule combinée est :
    score(t, d) = TF(t, d) × IDF(t)
    où IDF(t) = log(N / DF(t))
    N = nombre total de documents
    DF(t) = nombre de documents contenant le terme t

## BM25

BM25 (Best Matching 25) est un algorithme de classement qui améliore TF-IDF
en introduisant deux raffinements importants :

1. **Saturation du TF** : au-delà d'un certain nombre d'occurrences, l'ajout
   d'occurrences supplémentaires apporte un gain de score décroissant. Le
   paramètre k1 contrôle cette saturation.

2. **Normalisation par la longueur** : un document long a naturellement plus
   de termes, ce qui pourrait biaiser le score. Le paramètre b contrôle
   l'importance de cette normalisation.

La formule BM25 est :
    score(t, d) = IDF(t) × (TF(t,d) × (k1 + 1)) / (TF(t,d) + k1 × (1 - b + b × |d| / avgdl))

Valeurs typiques : k1 = 1.5, b = 0.75

BM25 est utilisé par défaut dans des moteurs de recherche majeurs comme
Elasticsearch et Apache Solr.

## Évaluation

La qualité d'un système de recherche se mesure notamment par :

- **Précision** : proportion de documents pertinents parmi les documents
  retournés. Précision@k mesure la précision sur les k premiers résultats.

- **Rappel** : proportion de documents pertinents retrouvés par rapport
  à l'ensemble des documents pertinents existants.

- **F-mesure** : moyenne harmonique de la précision et du rappel.

## Améliorations courantes

Pour améliorer la qualité de la recherche, on peut appliquer :
- Le stemming : réduction des mots à leur racine (voitures → voitur)
- La lemmatisation : réduction à la forme canonique (voitures → voiture)
- L'élimination des mots vides (stop words) : les mots trop fréquents
  comme "le", "de", "et" sont ignorés car peu discriminants
- L'expansion de requête : ajout de synonymes pour élargir la recherche
