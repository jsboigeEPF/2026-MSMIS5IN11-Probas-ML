# Tracking Plan — Health Fact Checker

## Objectif
Suivre l'avancement. Lire ce fichier avant de travailler et le mettre à jour après chaque tâche.
Le projet comporte deux parties séquentielles.

**Statuts :**
- [ ] En attente
- [~] En cours
- [x] Réalisé (implémentation et tests validés)

# PARTIE 1 — Traitement des données et moteur RAG

**Objectif :** construire et valider le chargement, l'indexation et la recherche hybride.

| ID | Tâche | Statut | Critères de validation |
|---|---|---|---|
| P1.1 | Inspecter les TSV et les documents de preuves | [x] | Colonnes, formats, IDs, liens et limites documentés (voir `Architecture.md` §2) |
| P1.2 | Charger et prétraiter les `.txt` + lire/filtrer les TSV (`ingest.py`) | [ ] | Fichiers et métadonnées chargés ; lignes invalides journalisées ; fichiers vides gérés ; 5 IDs orphelins examinés |
| P1.2b | Analyser les 5 IDs orphelins | [ ] | Les IDs présents dans les documents mais absents des données valides sont identifiés et documentés |
| P1.3 | Découper les documents en chunks | [ ] | Chunking configurable ; IDs uniques ; `claim_id` et métadonnées conservés |
| P1.4 | Vérifier l'environnement et générer les embeddings | [ ] | Compatibilité Python / torch / chromadb vérifiée ; modèle d'embedding validé et documenté |
| P1.5 | Construire l'index ChromaDB persistant (`full` et `no_test`) | [ ] | Index sauvegardé, rechargé et interrogeable |
| P1.6 | Construire l'index BM25 persistant | [ ] | Recherche lexicale valide, IDs de chunks valides |
| P1.7 | Implémenter la recherche hybride | [ ] | Vectoriel + BM25 + RRF corrects |
| P1.8 | Ajouter le reranking optionnel | [ ] | `BAAI/bge-reranker-base` activable/désactivable |
| P1.9 | Tester les composants de recherche | [ ] | Tests de chargement, chunking, recherche, classement, cas limites |

**Fin de la Partie 1 :** les deux index fonctionnent (`full` et `no_test`), la recherche hybride est validée avec et sans reranking, les métadonnées sont préservées.

# PARTIE 2 — LLM, vérification et évaluation

**Objectif :** classification des claims, vérification des citations et évaluation expérimentale.

| ID | Tâche | Statut | Critères de validation |
|---|---|---|---|
| P2.1 | Choisir le LLM, configurer le client et l'accès API | [ ] | Fournisseur décidé ; appels, timeouts, erreurs gérés ; secrets protégés |
| P2.2 | Créer prompts et schémas Pydantic | [ ] | Sortie structurée validée ; quatre labels imposés |
| P2.3 | Implémenter la baseline LLM seul | [ ] | Claim seul ; aucune preuve ni label fourni |
| P2.4 | Implémenter le pipeline RAG hybride | [ ] | Passages récupérés correctement fournis au LLM |
| P2.5 | Implémenter la vérification des citations | [ ] | IDs invalides et citations non soutenues détectés |
| P2.6 | Implémenter l'abstention et la gestion d'erreurs | [ ] | Preuves insuffisantes et échecs gérés ; règle d'abstention fixée avant les expériences |
| P2.7 | Implémenter les métriques | [ ] | Accuracy, Macro-F1, Precision, Recall, Citation Support Rate, taux d'abstention |
| P2.8 | Lancer les expériences E1 à E6 et comparer | [ ] | Protocole d'évaluation validé par l'équipe ; paramètres sauvegardés |
| P2.9 | Implémenter la CLI et la documentation | [ ] | Commandes fonctionnelles ; README et tests à jour |
| P2.10 | Transcrire les résultats BERT/SciBERT de l'article dans `paper_results.csv` | [ ] | Valeurs recopiées exactement ; entrée utilisée par chaque modèle indiquée ; comparaison marquée « indicative » si besoin |

**Fin de la Partie 2 :** les deux pipelines fonctionnent, vérification et abstention sont testées, expériences reproductibles, résultats documentés.

# Règles de travail de l'agent

1. Lire `Architecture.md`, `Agent.md` et ce fichier avant d'implémenter.
2. Inspecter le code existant avant de créer ou modifier des fichiers.
3. Travailler sur une tâche à la fois, en respectant les dépendances.
4. Terminer ou reprendre une tâche en cours avant d'en commencer une autre.
5. Code simple : pas d'abstraction, de dépendance ni de refactoring inutiles.
6. Lancer les tests concernés avant de marquer une tâche `Réalisé`.
7. Mettre à jour ce fichier juste après chaque tâche (`En cours` au début, `Réalisé` après validation, note courte si partielle ou bloquée).
8. Ne jamais écraser du code qui fonctionne sans raison claire.
9. Ne pas commencer la Partie 2 avant validation des composants requis de la Partie 1.
10. En fin de session : tâches terminées, travail restant, blocages, prochaine tâche recommandée.

## Décisions ouvertes

- Fournisseur et modèle du LLM (P2.1).
- Traitement des abstentions dans les métriques.
- Confirmation du professeur : citer les résultats BERT/SciBERT de l'article suffit-il ?
- Contenu de `AGENTS.md` à la racine du dépôt (peut chevaucher `Agent.md`).

## Résumé de l'avancement

| Partie | Réalisé | En cours | En attente |
|---|---:|---:|---:|
| Partie 1 | 1 | 0 | 9 |
| Partie 2 | 0 | 0 | 10 |

**L'agent doit garder ce résumé synchronisé avec les statuts des tâches.**