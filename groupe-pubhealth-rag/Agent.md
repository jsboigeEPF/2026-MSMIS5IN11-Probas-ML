# Agent.md — Règles du projet Health Fact Checker

## 1. Objectif

Construire un système expérimental de vérification de claims de santé à partir de
**PUBHEALTH uniquement**. Pour chaque claim, le système doit :

- prédire un verdict : `true`, `false`, `mixture` ou `unproven` ;
- fournir une explication courte ;
- citer les passages utilisés en mode RAG ;
- s'abstenir lorsque les preuves disponibles ne permettent pas de conclure.

C'est un outil de recherche et d'aide à la vérification, pas un outil de diagnostic ou de conseil médical.

## 2. Développement

- Lire `Architecture.md` et `Tracking_Plan.md` avant toute modification importante.
- Respecter l'architecture et les responsabilités des modules.
- Python simple, lisible, modulaire.
- Pas de framework, service ou dépendance sans nécessité démontrée.
- Éviter les abstractions prématurées, les agents autonomes et les appels en chaîne inutiles.
- Ne pas dupliquer une fonctionnalité existante.
- Paramètres importants dans `src/config.py`.
- Commentaires uniquement pour une logique non évidente.
- En cas de doute, choisir la solution la plus simple et documenter brièvement le choix. Ne pas implémenter une nouvelle fonctionnalité avant validation de la tâche précédente du Tracking_Plan.md.

## 3. Données et prévention des fuites

- Utiliser uniquement : `data/pubhealth/train.tsv`, `dev.tsv`, `test.tsv` et
  `data/sources/PUBHEALTH_EVIDENCE_DOCS/`.
- Aucun corpus externe (PubMed, OMS, HAS, etc.).
- Lire `claim_id` comme texte. Lien avec les documents : `str(claim_id).zfill(5)`
  → `doc_<ID>_<N>.txt`.
- Appliquer la règle de filtrage de `Architecture.md` §2.3 (label valide et `claim_id` numérique) et journaliser les lignes écartées.
- Vérifier valeurs manquantes, doublons, formats, identifiants et liens claims/documents.
- Conserver les métadonnées et identifiants permettant de retrouver chaque document et chaque chunk.
- Ne jamais inventer titre, URL, auteur ou autre métadonnée absente.
- Ne jamais transmettre au LLM : labels, `explanation`, `main_text`, `sources` du dataset ni autre élément de correction.
- Les labels de test ne servent qu'après les prédictions, pour calculer les métriques.
- Les documents sont liés à des claims précis, y compris de test : appliquer le protocole d'évaluation validé par l'équipe et le documenter.
- Ne pas modifier les fichiers bruts. Données transformées dans `data/processed/`.

## 4. Recherche et génération RAG

- Recherche hybride : vectorielle + BM25, puis fusion RRF.
- Reranking activable/désactivable pour comparer les deux configurations.
- Conserver la provenance de chaque passage jusqu'à la réponse finale.
- Ne fournir au LLM que les passages récupérés et les informations nécessaires.
- Le LLM s'appuie uniquement sur les éléments fournis ; il n'invente ni preuve ni référence.
- Sans passage pertinent : abstention ou `unproven` selon les règles définies.
- Prompts séparés du code Python.

## 5. Format et validation des réponses

Format commun baseline et RAG :

```json
{
  "verdict": "mixture",
  "confidence": 0.82,
  "refs": ["chunk_001"],
  "explanation": "Explication courte.",
  "abstain": false
}
```

- `verdict` : un des quatre labels autorisés.
- `confidence` : estimation du LLM, pas une probabilité calibrée.
- `refs` : uniquement des identifiants de chunks réellement fournis au LLM ; vide pour la baseline.
- `explanation` : concise, sans dépasser les preuves disponibles.
- `abstain` : explicite.

Chaque sortie est validée avec Pydantic. Une sortie invalide n'est jamais acceptée silencieusement.

## 6. Citations et abstention

- Vérifier en Python que chaque identifiant cité existe et faisait partie des passages transmis au LLM.
- Vérifier séparément que les passages cités soutiennent l'explication et le verdict.
- Validité d'un identifiant ≠ pertinence scientifique de la citation.
- Citation invalide ou non soutenue : au maximum une nouvelle tentative.
- Si le problème persiste : signaler l'échec de vérification ou s'abstenir. Ne jamais présenter la réponse comme vérifiée.
- La vérification par LLM est une estimation automatisée, pas une garantie de vérité médicale.

## 7. Expériences et évaluation

Expériences (détail dans `Architecture.md` §3.2) :

- E0 : résultats BERT/SciBERT de l'article (transcrits) ;
- E1 : LLM seul sur les 1233 claims de test ;
- E2 : LLM seul sur les 63 claims avec documents ;
- E3/E4 : RAG hybride sans/avec reranking, index `full`, sur les 63 claims ;
- E5/E6 : RAG hybride sans/avec reranking, index `no_test`, sur les 63 claims.

Métriques minimales : Accuracy, Macro-F1, Precision et Recall (par classe et macro),
Citation Support Rate (RAG), taux d'abstention.

Règles :
- Définir **avant** les expériences comment les abstentions comptent dans les métriques.
- Ne jamais utiliser les labels de test pour ajuster prompts, paramètres ou modèles.
  Le réglage se fait sur `dev`.
- Ne pas sélectionner les meilleurs résultats d'après le test.
- Conserver prédictions, labels de référence, paramètres et résultats de chaque expérience.
- Métriques calculées par scripts reproductibles.
- Examiner des erreurs : faux verdicts, preuves manquantes, citations non pertinentes, abstentions.
- Extraire les résultats BERT/SciBERT de l'article sans réimplémenter ni réentraîner ces modèles.
- Préciser que la comparaison avec l'article est indicative si données, splits ou protocoles diffèrent.
- Signaler les limites : 63 claims seulement, classes déséquilibrées, peu de `unproven`.

## 8. Tests attendus

- chargement des données, filtrage des lignes invalides, conservation des métadonnées ;
- lien `claim_id` ↔ documents (zéros initiaux) ;
- découpage en chunks et unicité des identifiants ;
- recherche vectorielle, BM25 et fusion RRF ;
- comportement avec une recherche vide ;
- validation du JSON et des labels ;
- références inconnues ou non fournies au LLM ;
- citations non soutenues ;
- erreurs API et réponses LLM mal formées ;
- calcul des métriques, y compris les abstentions.

Cas fonctionnels : claim clair, claim ambigu, preuves contradictoires, absence de preuve, passages hors sujet.

## 9. Reproductibilité et secrets

- Fixer et documenter les versions des dépendances.
- Centraliser modèles et paramètres dans la configuration.
- Enregistrer les paramètres de chaque expérience.
- Résultats dans `results/`, sans écraser les expériences précédentes sans raison.
- Clés API dans `.env` ; ne jamais commiter `.env`, données sensibles ou secrets.
- Maintenir `.env.example` à jour (noms des variables, sans valeurs).

## 10. Gestion des erreurs

Messages explicites et comportement maîtrisé en cas de : fichier absent ou mal formé,
ligne invalide, document sans texte exploitable, index absent ou incomplet,
aucun passage récupéré, réponse LLM invalide, erreur API, citation invalide ou non soutenue.
Ne pas masquer les erreurs par des valeurs par défaut trompeuses. Distinguer erreur technique,
absence de preuve et verdict `unproven`.

## 11. Avant de terminer une tâche

1. Vérifier le respect de `Architecture.md` et de ce fichier.
2. Exécuter les tests concernés.
3. Vérifier qu'aucune donnée de test n'a servi à la prédiction ou au réglage.
4. Mettre à jour la documentation et `Tracking_Plan.md`.
5. Résumer les fichiers modifiés, les tests exécutés et les limites restantes.

**Principe directeur : construire le système le plus simple qui permette une comparaison fiable, reproductible et traçable.**