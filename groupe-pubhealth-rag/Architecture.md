# Architecture — Health Fact Checker

## 1. Mission

Application Python qui classe des claims de santé du dataset PUBHEALTH et compare :

1. **Baseline LLM** : claim envoyé à un LLM sans document récupéré.
2. **RAG hybride** : claim + passages récupérés dans le corpus de preuves PUBHEALTH.

Les résultats BERT/SciBERT de l'article de référence (Kotonya & Toni, EMNLP 2020)
servent uniquement de baseline supervisé externe. Ces modèles ne sont ni
réimplémentés ni réentraînés.

L'application doit être simple, modulaire, reproductible et exécutable
depuis la racine du projet `groupe-pubhealth-rag/`.

## 2. Données et règles

### 2.1 Fichiers

- `data/pubhealth/train.tsv`, `dev.tsv`, `test.tsv`
- `data/sources/PUBHEALTH_EVIDENCE_DOCS/doc_<CLAIM_ID>_<N>.txt` (4200 fichiers, un seul niveau)
- Données transformées : `data/processed/` (les fichiers bruts ne sont jamais modifiés)

### 2.2 Colonnes réelles des TSV (validées en P1.1)

`claim_id`, `claim`, `date_published`, `explanation`, `fact_checkers`,
`main_text`, `sources`, `label`, `subjects`.
`test.tsv` contient en plus `Unnamed: 0` (index parasite, ignoré) et **possède bien une colonne `label`**.

### 2.3 Règle de lecture et de filtrage

Les TSV contiennent des lignes parasites (fragments de champs longs).
Règle appliquée à train, dev et test :

1. lire `claim_id` comme **texte** ;
2. conserver une ligne seulement si `label` ∈ {`true`, `false`, `mixture`, `unproven`}
   **et** `claim_id` est numérique ;
3. enregistrer le nombre de lignes écartées par split.

Résultats validés :

| Split | Lignes valides | Attendu (énoncé) | Claims avec documents |
|---|---:|---:|---:|
| train | 9804 | 9817 | 403 |
| dev | 1214 | 1227 | 44 |
| test | 1233 | 1235 | 63 |

28 lignes écartées au total (13 train, 13 dev, 2 test). Aucun `claim_id` dupliqué après filtrage.

### 2.4 Lien claim ↔ documents

- Fichier : `doc_<CLAIM_ID>_<N>.txt` avec `CLAIM_ID` sur **5 chiffres** (`str(claim_id).zfill(5)`).
- `<N>` est l'indice du document pour ce claim. Il ne commence pas toujours à 00.
- Le corpus couvre **515 identifiants** de claims, soit ~5 % des claims.
  510 correspondent à des lignes valides des splits ; **5 sont à examiner**
  (claims écartés par le filtre ou documents orphelins).

### 2.5 Règles anti-fuite

- Ne jamais envoyer au LLM : labels, `explanation`, `main_text`, `sources` du dataset.
- Les labels de test servent uniquement au calcul des métriques, après les prédictions.
- Les documents sont rattachés à des claims précis, **y compris des claims de test** :
  le corpus n'est pas indépendant du benchmark. Cette limite doit figurer dans le rapport.
- Ne jamais inventer de métadonnée (titre, URL, auteur) absente des données.

## 3. Protocole d'évaluation (à confirmer)

Constat : seuls **63 des 1233 claims de test** ont des documents associés.

Le protocole d'évaluation vise à limiter le risque de fuite d'information (data leakage) entre les documents de preuve et les claims du jeu de test.

Constat :

Parmi les 1233 claims du test, seuls 63 disposent de documents de preuve associés dans le corpus PUBHEALTH_EVIDENCE_DOCS.

Pour évaluer correctement l'apport du RAG, plusieurs configurations seront comparées :

LLM seul sur l'ensemble du jeu de test ;
LLM seul sur le sous-ensemble des 63 claims disposant de documents ;
RAG avec accès à tous les documents disponibles ;
RAG avec exclusion des documents directement associés aux claims du test.
Cette comparaison permet de distinguer :

ce que le système réussit grâce à la présence de la source originale ;
ce que le système réussit grâce à sa capacité de recherche et de raisonnement.
Le protocole d'évaluation définitif sera validé par l'équipe avant les expériences finales.

### 3.1 Deux configurations d'index

| Index | Contenu | Usage |
|---|---|---|
| `full` | Les 4200 documents | Cas favorable : la source du claim est disponible |
| `no_test` | Documents des claims de test retirés | Cas honnête : aucune source exacte du claim |

### 3.2 Expériences

| # | Système | Claims évalués | Remarque |
|---|---|---|---|
| E0 | BERT/SciBERT (article) | test complet | Chiffres transcrits, comparaison indicative |
| E1 | LLM seul | 1233 (test complet) | Comparaison la plus proche du papier |
| E2 | LLM seul | 63 (sous-ensemble) | Référence sur les mêmes claims que le RAG |
| E3 | RAG hybride sans reranking | 63, index `full` | |
| E4 | RAG hybride avec reranking | 63, index `full` | |
| E5 | RAG hybride sans reranking | 63, index `no_test` | Mesure l'effet de la fuite |
| E6 | RAG hybride avec reranking | 63, index `no_test` | |

La différence E3/E4 vs E5/E6 est un résultat en soi : elle sépare ce que le système
réussit « parce qu'il a la source » de ce qu'il réussit en raisonnant.
Sur les 1170 claims restants sans document propre, la bonne réponse du RAG est
l'abstention ; on peut mesurer le taux d'abstention du RAG sur un échantillon
de ces claims **(à confirmer)**.

### 3.3 Limites à écrire dans le rapport

- 63 claims : échantillon petit, résultats bruités, très peu de `unproven`.
- Classes déséquilibrées (unproven ≈ 3 %) : l'accuracy seule est trompeuse.
- Comparaison avec l'article indicative si splits, filtrage ou protocole diffèrent.

## 4. Flux de travail

### 4.1 Indexation (une seule fois, reconstruite si le corpus ou la config change)

```mermaid
flowchart TD
    A["data/sources/PUBHEALTH_EVIDENCE_DOCS/*.txt"] --> B["Chargement et nettoyage"]
    B --> C["Découpage en chunks"]
    C --> D["chunk_id + métadonnées"]
    C --> E["Embeddings"]
    D --> F["Index ChromaDB"]
    E --> F
    D --> G["Index BM25"]
```

Par chunk : `chunk_id` (unique, stable), `document_id`, `claim_id`, `text`, `filename`,
et `url`/`title` si disponibles. Le champ `claim_id` permet de construire l'index `no_test`.

Chunking initial : ~500 tokens, chevauchement 75, découpe par paragraphes
si possible, paramètres configurables.
Modèle d'embedding (documents et requêtes) : À sélectionner après validation de l'environnement Python et des dépendances. Première option envisagée : `BAAI/bge-small-en-v1.5.`

### 4.2 Vérification d'un claim

```mermaid
flowchart TD
    A["Claim"] --> B["Normalisation"]
    B --> C["Baseline LLM seul"]
    B --> E["RAG hybride"]
    E --> F1["Recherche sémantique (ChromaDB)"]
    E --> F2["Recherche lexicale (BM25)"]
    F1 --> G["Fusion RRF"]
    F2 --> G
    G --> H["Reranking optionnel"]
    H --> I["Top passages"]
    I --> J["LLM : claim + preuves"]
    J --> K["JSON structuré"]
    K --> L["Validation sortie et refs"]
    L --> M["Vérification du support des citations"]
    M --> N["Réponse finale ou abstention"]
    C --> O["Évaluation"]
    N --> O
```

Recherche hybride :
1. top 20 via ChromaDB ; 2. top 20 via BM25 ; 3. fusion RRF ;
4. Reranker : à déterminer après validation de l'environnement. Première option envisagée : BAAI/bge-reranker-base.
avec `chunk_id` et métadonnées. Tous ces nombres sont configurables.
Sans preuve utile, le système doit pouvoir s'abstenir.

## 5. Contrat de sortie du LLM

Même structure pour la baseline et le RAG :

```json
{
  "verdict": "mixture",
  "confidence": 0.82,
  "refs": ["chunk_001", "chunk_014"],
  "explanation": "Explication courte fondée uniquement sur l'entrée disponible.",
  "abstain": false
}
```

- `verdict` : `true`, `false`, `mixture` ou `unproven`.
- `confidence` : flottant entre 0 et 1, estimation du LLM, non calibrée.
- `refs` : identifiants de chunks utilisés ; vide pour la baseline.
- `explanation` : justification concise ; en RAG, fondée sur les passages récupérés.
- `abstain` : booléen explicite.

Validation Pydantic : labels inconnus, confiance invalide et sorties mal formées sont rejetés.
Les mêmes noms de champs sont utilisés dans le schéma, les prompts, les prédictions sauvegardées et l'évaluation.

**`unproven` et `abstain` sont deux notions distinctes** : `unproven` est un label
du dataset (les preuves existent mais ne tranchent pas) ; `abstain` signifie que
le système n'a pas assez de preuves récupérées pour conclure.

## 6. Vérification des citations

1. **Validation Python** : chaque ID de `refs` doit faire partie des passages réellement fournis au LLM.
2. **Support de la citation** : un second appel LLM juge si chaque passage cité soutient l'explication ou le verdict (booléen + courte raison).
3. **Cohérence verdict/preuves**.

Si les références sont invalides ou non soutenues : réponse non marquée « vérifiée »,
abstention ou **une seule** nouvelle tentative. Les résultats de vérification restent
séparés de la prédiction d'origine. Le vérificateur est une aide, pas une preuve médicale.

## 7. Métriques

Pour chaque expérience :

- **Accuracy** ;
- **Macro-F1** ;
- **Precision et Recall**, par classe et en macro ;
- **Citation Support Rate** = proportion de citations jugées soutenues par leur passage
  (correspond à la *citation fidelity* de l'énoncé) ;
- **Taux d'abstention** (indicateur complémentaire).

**Traitement des abstentions (à confirmer, à fixer avant toute expérience) :**
une abstention compte comme une prédiction incorrecte dans l'Accuracy et la Macro-F1 (lecture stricte).
On rapporte aussi l'accuracy sur les réponses non abstenues et la couverture
(part de claims non abstenus) pour que le compromis soit visible.

Les scores de l'article ne sont comparés directement que si split, mapping des labels,
définition des métriques et protocole correspondent ; sinon la comparaison est « indicative ».
`results/paper_results.csv` indique, pour chaque ligne, **l'entrée utilisée par le modèle**
(claim seul, claim + texte, etc.) ; aucune valeur n'est estimée ou inventée.

## 8. Structure du projet

```text
groupe-pubhealth-rag/
├── data/
│   ├── pubhealth/            # train.tsv, dev.tsv, test.tsv (bruts)
│   ├── sources/PUBHEALTH_EVIDENCE_DOCS/   # doc_*.txt (bruts)
│   └── processed/            # données nettoyées, tables de liens, chunks
├── storage/                  # index générés, non versionnés
│   ├── chroma_db/
│   └── bm25_index/
├── results/
│   ├── predictions/
│   ├── metrics/
│   └── paper_results.csv
├── docs/
├── notebooks/
├── src/
│   ├── config.py             # chemins, modèles, paramètres (à créer)
│   ├── ingest.py             # lecture, filtrage, liens claim↔docs, chunks
│   ├── embeddings.py         # modèle d'embedding
│   ├── retrieval.py          # ChromaDB, BM25, RRF, reranking
│   ├── rag_pipeline.py       # baseline LLM, RAG, vérification des citations
│   ├── evaluation.py         # métriques et comparaisons
│   └── app.py                # point d'entrée CLI
├── tests/
│   ├── test_ingest.py
│   ├── test_retrieval.py
│   └── test_rag.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── Architecture.md
├── Agent.md
└── Tracking_Plan.md
```

Si un module devient trop long, on le scinde plus tard en sous-paquets
(`ingestion/`, `retrieval/`, `generation/`, `pipeline/`, `evaluation/`). Pas avant.

| Module | Responsabilité |
|---|---|
| `config.py` | Chemins, noms de modèles, chunking, nombres de candidats, reranking, paramètres LLM |
| `ingest.py` | Lecture/filtrage des TSV, liens `claim_id`↔documents, nettoyage, chunking |
| `embeddings.py` | Chargement du modèle et encodage claims/chunks |
| `retrieval.py` | ChromaDB, BM25, fusion RRF, reranking optionnel |
| `rag_pipeline.py` | Client LLM, prompts, schémas Pydantic, baseline, RAG, vérification des citations |
| `evaluation.py` | Métriques et comparaison des expériences |
| `app.py` | Commandes `index`, `predict`, `evaluate` |

Pas d'agents, de serveur MCP, de framework web ni de base de données autre que ChromaDB.
Les prompts sont stockés dans des fichiers séparés du code Python.

## 9. Configuration et dépendances

Tout paramètre ajustable est dans `src/config.py` : chemins, modèles, taille/chevauchement
des chunks, candidats vectoriel/BM25, top-K, reranking, LLM et paramètres de génération.
Les clés API sont dans `.env` (jamais commité). `.env.example` est versionné.

Dépendances prévues : `pandas`, `numpy`, `tqdm`, `scikit-learn`, `sentence-transformers`,
`chromadb`, `rank-bm25`, `pydantic`, `python-dotenv`, `pytest`, le SDK officiel du LLM choisi.
Pas de LangChain pour l'orchestration.
Les versions sont figées dans `requirements.txt`. Python 3.15 peut être incompatible avec
`torch` et `chromadb` : vérifier avant la Part 1 (tâche P1.4) et, si besoin,
recréer le `.venv` avec Python 3.12 ou 3.13.

## 10. Commandes (depuis la racine du projet)

1. `python -m src.app index` : construire ou reconstruire les index.
2. `python -m src.app predict --mode baseline` : LLM seul.
3. `python -m src.app predict --mode rag` : RAG hybride.
4. `python -m src.app evaluate` : métriques et fichiers de comparaison.

Ne pas reconstruire les index à chaque prédiction.

## 11. Qualité et sécurité

- Ne jamais commiter clés API, `.env`, `.venv` ou index volumineux.
- Sauvegarder modèle et configuration avec chaque expérience.
- Conserver `chunk_id` et métadonnées de la récupération jusqu'à la vérification.
- Gérer sans crash : documents manquants, récupération vide, JSON mal formé, erreurs API, citations invalides.
- Si les preuves sont insuffisantes : s'abstenir, jamais inventer de sources.

## 12. Décisions du groupe

| Sujet | Décision |
|---|---|
| Baseline supervisé | BERT/SciBERT de l'article, résultats transcrits, sans entraînement |
| Protocole d'évaluation | Option D (section 3) |
| Langue des documents | Français |
| Champ de l'explication | `explanation` |
| Fournisseur/modèle LLM | **À décider** |
| Traitement des abstentions | **À confirmer** (section 7) |
| BERT entraîné par le groupe | Non, sauf demande du professeur **(à confirmer)** |