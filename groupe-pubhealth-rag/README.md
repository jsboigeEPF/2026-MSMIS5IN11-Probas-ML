# Health Fact Checker — Vérification d'affirmations de santé avec citations

## Groupe

| Membre | Contribution principale |
|---|---|
| (@julianapgir) | Partie 1 : traitement des données, indexation et recherche hybride |
| (@caro04lin) | Partie 2 : LLM, vérification des citations et évaluation |

## Sujet

- **Identifiant du catalogue :** E2 — Vérification d'affirmations de santé avec citations
- **Problématique :** les affirmations de santé circulent plus vite que leurs démentis. Comment classer une affirmation (vraie, fausse, mitigée, non vérifiable) en s'appuyant sur des passages de sources traçables, et comment s'abstenir quand les preuves manquent ?
- **MVP :** à partir du jeu PUBHEALTH (Kotonya & Toni, EMNLP 2020), recherche de passages dans un corpus de sources, puis classification par LLM avec citation obligatoire des passages utilisés. Nous comparons :
  1. **Baseline LLM** : l'affirmation est envoyée au LLM sans aucun document.
  2. **RAG hybride** : l'affirmation et les passages récupérés (ChromaDB + BM25 + fusion RRF, reranking optionnel) sont envoyés au LLM.
- **Baseline supervisé externe :** les résultats BERT, SciBERT et BioBERT de l'article (Table 4) sont transcrits dans `results/paper_results.csv`. Ces modèles ne sont ni réimplémentés ni réentraînés.
- **Critères de réussite :** exactitude par rapport à la baseline sans recherche, fidélité des citations vérifiée, taux d'abstention.

## Architecture

```mermaid
flowchart TD
    A["Documents de preuves (.txt)"] --> B["Chargement et nettoyage"]
    B --> C["Découpage en chunks"]
    C --> D["Embeddings"]
    C --> E["Index BM25"]
    D --> F["Index ChromaDB"]

    G["Affirmation"] --> H["Baseline LLM seul"]
    G --> I["Recherche hybride"]
    F --> I
    E --> I
    I --> J["Fusion RRF + reranking optionnel"]
    J --> K["LLM : affirmation + passages"]
    K --> L["Vérification des citations"]
    L --> M["Réponse ou abstention"]
    H --> N["Évaluation"]
    M --> N
```

### Organisation du code

```text
groupe-pubhealth-rag/
├── data/                  # non versionné, sauf data/README.md
│   ├── README.md          # provenance, licence, emplacement des fichiers
│   ├── pubhealth/         # train.tsv, dev.tsv, test.tsv
│   ├── sources/PUBHEALTH_EVIDENCE_DOCS/   # doc_<CLAIM_ID>_<N>.txt
│   └── processed/         # chunks.jsonl, chunk_embeddings.npy
├── storage/               # index générés (non versionnés)
├── results/               # prédictions, métriques, paper_results.csv
├── notebooks/             # 01_retrieval_analysis.ipynb
├── src/
│   ├── config.py          # chemins, modèles, paramètres
│   ├── ingestion/         # chargement des données, chunking, indexation
│   ├── retrieval/         # embeddings, ChromaDB, BM25, RRF, reranking
│   ├── generation/        # client LLM, prompts, schémas Pydantic
│   ├── pipeline/          # baseline LLM, RAG, vérification des citations
│   ├── evaluation/        # métriques et comparaisons
│   └── main.py            # point d'entrée en ligne de commande
├── tests/
├── Architecture.md        # architecture et contrat d'interface (section 12)
├── Agent.md               # règles de développement
└── Tracking_Plan.md       # suivi d'avancement
```

### Travail en parallèle

La Partie 1 (données et moteur de recherche) et la Partie 2 (LLM, vérification, évaluation) sont développées en parallèle. Elles sont alignées par le contrat d'interface de `Architecture.md` (section 12) : `RetrievedChunk`, `search()`, `load_claims()` et `build_index()`. La Partie 1 est terminée : `search()` renvoie de vrais passages (plus de chunks `STUB`).

### Décision de conception : un seul index, exclusion à la requête

Le protocole prévoit deux configurations d'index (`full` et `no_test`). Au lieu de construire deux index, nous en construisons **un seul**, qui contient les 18 290 chunks issus de 3 848 documents (4 194 chargés, 346 écartés), et nous excluons les documents des claims de test **au moment de la requête** (paramètre `exclude_claim_ids` de `search()`, avec `get_test_claim_ids()` pour obtenir la liste).

- **Index `full` :** requête sans exclusion.
- **Index `no_test` :** requête avec `exclude_claim_ids` = identifiants des claims de test.

Le résultat est équivalent à deux index séparés, sans recalculer les embeddings (environ 45 min en CPU) ni dupliquer le stockage. Les index sont persistants : ChromaDB dans `storage/chroma_db/` et BM25 dans `storage/bm25_index/` (non versionnés).

### Contrat de sortie du LLM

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

`unproven` (label du dataset : les preuves existent mais ne tranchent pas) et `abstain` (le système n'a pas assez de preuves récupérées) sont deux notions distinctes.

### Modèles et services externes

- Embeddings : `BAAI/bge-small-en-v1.5` (384 dimensions).
- Reranking : `BAAI/bge-reranker-base` (optionnel, désactivé par défaut).
- LLM : [à compléter : fournisseur et modèle].

## Installation

Prérequis : Git et **Python 3.12 ou 3.13** (`torch` et `chromadb` ne sont pas encore compatibles avec Python 3.15).

```powershell
git clone https://github.com/julianapgir/2026-MSMIS5IN11-Probas-ML.git
cd 2026-MSMIS5IN11-Probas-ML
python -m venv .venv
.venv\Scripts\Activate.ps1
cd groupe-pubhealth-rag
pip install -r requirements.txt
```

**Données (non versionnées) :** télécharger PUBHEALTH et les documents de preuves depuis le [dossier OneDrive du groupe](https://epfedu-my.sharepoint.com/:f:/g/personal/juliana_patinogiraldo_epfedu_fr/IgBjeFuy1L2QSabM5qwbWczvAaCvhiiZbhhMntBQ-VkYE1A?e=jOaszZ), puis les placer ainsi (détails dans `data/README.md`) :

- `data/pubhealth/train.tsv`, `dev.tsv`, `test.tsv`
- `data/sources/PUBHEALTH_EVIDENCE_DOCS/doc_*.txt` (4 200 fichiers, un seul niveau)

**Index de recherche (une seule fois) :** les index ne sont pas versionnés, chaque membre les construit localement.

```powershell
python -c "from src.ingestion.indexer import build_index; build_index()"
```

- Si `data/processed/chunks.jsonl` et `data/processed/chunk_embeddings.npy` sont présents (fournis par la Partie 1), les embeddings ne sont pas recalculés : 1 à 2 minutes.
- Sinon, les chunks et les embeddings sont calculés : environ 45 min sur CPU.

**Configuration :** copier `.env.example` vers `.env` puis renseigner localement les valeurs (clé API du LLM). Ne jamais commiter `.env`.

## Utilisation

Commandes disponibles depuis `groupe-pubhealth-rag/` :

```powershell
python -m src.main index
python -m src.main predict --mode baseline --split test --limit 5
python -m src.main predict --mode rag --split test --limit 5 --no-rerank
python -m src.main experiment --id E1
python -m src.main experiment --id E2
python -m src.main experiment --id E3
python -m src.main experiment --id E4
python -m src.main experiment --id E5
python -m src.main experiment --id E6
python -m src.main evaluate
```

Exemples déjà fonctionnels :

```python
from src.ingestion.document_loader import load_claims, get_test_claim_ids
from src.retrieval.hybrid_search import search

test = load_claims("test")                          # sans label, explanation, main_text, sources
test_eval = load_claims("test", with_labels=True)   # uniquement pour calculer les métriques

chunks = search("Do vaccines cause autism?", top_k=5)                 # index full
chunks = search("Do vaccines cause autism?", top_k=5, rerank=True)    # avec reranking
chunks = search("Do vaccines cause autism?", top_k=5,
                exclude_claim_ids=get_test_claim_ids())               # index no_test
```

## Notebook d'analyse

`notebooks/01_retrieval_analysis.ipynb` (ouvrir avec le noyau Python du `.venv`) présente :

1. la distribution des labels, comparée à l'article ;
2. la longueur des documents de preuves ;
3. la longueur des chunks et les anomalies de découpage ;
4. un exemple de recherche BM25 ;
5. le même exemple en recherche hybride ;
6. le rappel du document source dans le top 5 ;
7. trois cas d'échec de la recherche.

Le rappel avec reranking n'est pas recalculé dans le notebook (lent sur CPU) : la valeur provient de `python -m src.evaluation.retrieval_check`.

## Tests

Commande non interactive, depuis `groupe-pubhealth-rag/` :

```powershell
python -m pytest tests/ -v
```

Les tests qui nécessitent les données ou les index sont ignorés (`skipped`) s'ils sont absents. Le test de reranking télécharge environ 1 Go la première fois.

**Résultat actuel (Partie 1) :** 46 tests passés. Ils couvrent :

- le nombre de lignes valides par split (9 804 / 1 214 / 1 233), les labels, les doublons de `claim_id` ;
- l'absence de fuite (labels, `explanation`, `main_text`, `sources` retirés par défaut) ;
- les 4 200 documents, les 515 identifiants de claims, les 5 identifiants orphelins, les claims avec documents (403 / 44 / 63) ;
- le chargement et le nettoyage des documents (fichiers vides, mal nommés, dossier absent) ;
- le chunking (fenêtres, chevauchement, taille maximale, identifiants uniques et stables) ;
- les embeddings (dimension, normalisation, pertinence d'une requête) ;
- la recherche BM25, vectorielle, la fusion RRF, le reranking et l'exclusion `no_test`.

Les tests de génération et de vérification des citations seront ajoutés avec la Partie 2.

## Données PUBHEALTH (inspection)

- **Colonnes :** `claim_id`, `claim`, `date_published`, `explanation`, `fact_checkers`, `main_text`, `sources`, `label`, `subjects`. `test.tsv` contient en plus un index parasite `Unnamed: 0`, ignoré.
- **Lignes parasites :** les TSV contiennent des fragments de champs longs. Nous gardons uniquement les lignes dont `label` ∈ {`true`, `false`, `mixture`, `unproven`} et dont `claim_id` est numérique (lu comme texte).

| Split | Lignes lues | Lignes valides | Écartées | Claims avec documents |
|---|---:|---:|---:|---:|
| train | 9 832 | 9 804 | 28 | 403 |
| dev | 1 221 | 1 214 | 7 | 44 |
| test | 1 235 | 1 233 | 2 | 63 |

- **Distribution des labels (3 splits cumulés, 12 251 claims) :** `true` 6 306, `false` 3 769, `mixture` 1 799, `unproven` 377 (3,1 %). Les proportions sont proches de celles de l'article.
- **Lien claim ↔ documents :** `CLAIM_ID` sur 5 chiffres (`zfill(5)`) ; l'indice `<N>` ne commence pas toujours à 00.
- **Couverture :** les 4 200 documents couvrent 515 identifiants de claims, soit environ 5 % du jeu.
- **Identifiants orphelins :** 5 identifiants (`13890`, `18462`, `31214`, `37294`, `39553`) ont des documents mais aucun claim valide dans les splits. Ils sont à examiner.
- **Documents de preuves :** 4 194 documents chargés sur 4 200 (6 fichiers vides écartés). Les textes sont des pages web brutes (menus et éléments de navigation inclus), sans titre ni URL séparés (`title` et `url` valent toujours `None`). Leur longueur est très inégale (médiane : 3 287 caractères, moyenne : 17 358, maximum : 14 588 037). 6 documents présentent des problèmes d'encodage (mojibake), non corrigés.
- **Chunking :** découpage par fenêtres de mots (350 mots ≈ 500 tokens, chevauchement de 55 mots ≈ 75 tokens, approximation sans tokenizer), garde-fou de 2 500 caractères par chunk. Les documents de plus de 50 000 caractères sont tronqués (184 documents) . Avant la correction du découpage, ces documents produisaient 7 196 chunks (32 % de l'index) ; leur part actuelle n'a pas été recalculée. Le chevauchement est réduit proportionnellement quand la fenêtre est arrêtée par le garde-fou de caractères. Les 346 documents qui ne sont que le message de page Twitter (`BOILERPLATE_MARKERS`) sont écartés avant le découpage.. Les paramètres sont dans `src/config.py`. Le texte des pages web n'est pas débarrassé de ses menus.
- **Résultat du chunking :** 18 290 chunks issus de 3 848 documents (22 454 chunks et 4 194 documents avant la correction du découpage et le filtrage des pages Twitter). 2 209 chunks (12,1 %) atteignent encore le garde-fou de 2 500 caractères ; 249 chunks font moins de 150 caractères. Aucun document ne dépasse 34 chunks. La longueur moyenne n'a pas été recalculée.
- **Embeddings :** `BAAI/bge-small-en-v1.5` (384 dimensions, vecteurs normalisés). Préfixe de requête BGE pour les affirmations, aucun préfixe pour les passages. Les vecteurs sont stockés dans `data/processed/` (non versionné).

## Résultats et évaluation

**Statut : expériences LLM non lancées** (elles démarrent après l'intégration des deux parties, tâche C.1). Seule la qualité de la recherche a été mesurée.

### Résultats de la recherche (P1.9)

Mesure : pour chaque claim de test ayant des documents (63), un chunk de son propre document figure-t-il dans le top 5 ? Cette mesure ne porte que sur l'index `full` (en `no_test`, le document propre est exclu par construction) et n'utilise aucun label. Commande : `python -m src.evaluation.retrieval_check`.

| Configuration | Claims | Document source dans le top 5 | Rappel | Avant correction |
|---|---:|---:|---:|---:|
| Hybride sans reranking | 63 | 42 | 67 % | 41 (65 %) |
| Hybride avec reranking | 63 | 38 | 60 % | 39 (62 %) |

- La correction du découpage ne change pas le rappel de façon significative (±1 claim sur 63) ; son effet porte sur la propreté de l'index. Le claim `03835` échoue par construction : son seul document était le message Twitter, désormais écarté.

- Vérification de l'exclusion `no_test` sur 20 claims : **0 fuite**.
- Avec 63 claims, l'écart de 2 claims entre les deux configurations n'est pas significatif.
- Limite : cette mesure vérifie la présence du document source, pas l'utilité des passages pour le verdict. Un reranker peut promouvoir un passage pertinent d'un autre document, compté ici comme un échec.
- Sur les 3 échecs examinés dans le notebook (sur 22), le document propre du claim est lui-même inutilisable (page d'erreur, titre de 33 caractères, titres d'actualité sans rapport). Les 19 autres échecs n'ont pas été examinés.

### Protocole prévu

Seuls 63 claims de test ont des documents. Deux configurations sont comparées :

| Index | Contenu | Usage |
|---|---|---|
| `full` | les 4 194 documents chargés | cas favorable : la source du claim est disponible |
| `no_test` | documents des claims de test exclus à la requête | cas honnête : aucune source exacte du claim |

| # | Système | Claims évalués | Index |
|---|---|---|---|
| E0 | BERT/SciBERT/BioBERT (article) | test complet | résultats transcrits |
| E1 | LLM seul | 1 233 (test complet) | aucun |
| E2 | LLM seul | 63 | aucun |
| E3 | RAG hybride sans reranking | 63 | `full` |
| E4 | RAG hybride avec reranking | 63 | `full` |
| E5 | RAG hybride sans reranking | 63 | `no_test` |
| E6 | RAG hybride avec reranking | 63 | `no_test` |

La différence E3/E4 contre E5/E6 sépare ce que le système réussit parce qu'il possède la source de ce qu'il réussit en raisonnant.

### Métriques

Accuracy, macro-F1, précision et rappel (par classe et en macro), Citation Support Rate (fidélité des citations) et taux d'abstention. Une abstention compte comme une prédiction incorrecte (lecture stricte, à confirmer) ; nous rapportons aussi l'accuracy sur les réponses non abstenues et la couverture.

### Résultats des expériences

| Expérience | Accuracy | Macro-F1 | Citation Support Rate | Abstention |
|---|---:|---:|---:|---:|
| E1 — LLM seul, test échantillonné | 0.400 | 0.254 | — | 0.200 |
| E2 — LLM seul, claims avec documents | 0.400 | 0.233 | — | 0.400 |
| E3 — RAG sans reranking, index `full` | 0.200 | 0.125 | 1.000 | 0.500 |
| E4 — RAG avec reranking, index `full` | — | — | — | — |
| E5 — RAG sans reranking, index `no_test` | 0.100 | 0.083 | 1.000 | 0.900 |
| E6 — RAG avec reranking, index `no_test` | — | — | — | — |

Ces scores portent sur un échantillon déterministe de 10 claims parmi les 63 claims de test avec documents; ils sont exploratoires et ne représentent pas le test complet. E4 et E6 sont indisponibles tant que le modèle de reranking ne peut pas être téléchargé. Les sorties détaillées sont dans `results/predictions/` et `results/metrics/`. Les 66 lignes excédentaires du run E1 interrompu sont conservées dans `results/predictions/E1_partial_run_archive.jsonl`; le fichier `E1.jsonl` contient les 10 prédictions évaluées.

Pour reproduire cet échantillon : `python -m src.main experiment --id E1 --limit 10` (idem pour E2, E3 et E5), puis `python -m src.main evaluate --experiments E1 E2 E3 E5 --limit 10`.

Les exemples défavorables seront présentés au même titre que les exemples favorables.

## Limites et plan B

### Limites connues

- **Petit échantillon :** seuls 63 des 1 233 claims de test ont des documents. Les résultats du RAG seront bruités et peu de claims `unproven` sont présents.
- **Classes déséquilibrées :** `unproven` ≈ 3 %. L'accuracy seule est trompeuse.
- **Corpus non indépendant du benchmark :** les documents sont rattachés à des claims précis, y compris des claims de test, d'où la configuration `no_test`.
- **Qualité des textes :** pages web brutes avec menus, documents tronqués à 50 000 caractères, quelques problèmes d'encodage. Sur 4 194 documents, 583 (13,9 %) font moins de 150 caractères ; 346 d'entre eux sont le même message de page Twitter (« JavaScript is disabled… »). Seul un échantillon de 8 documents courts a été lu. Les 346 documents du message Twitter sont écartés avant le découpage ; les autres documents courts ne sont pas filtrés.
- **Anomalie de découpage (corrigée) :** avant correction, 15 documents d'au moins 5 000 caractères produisaient plus de 2 chunks pour 1 000 caractères et totalisaient 3 847 chunks (17,1 % de l'index) ; cas extrême : `doc_36356_21`, un PDF converti sans espaces, 896 chunks. Cause : le garde-fou de 2 500 caractères coupait la fenêtre avant les 55 mots de chevauchement, et `start = max(end - overlap_words, start + 1)` faisait avancer le chunk d'un seul mot. Le chevauchement est maintenant proportionnel (`doc_36356_21` : 24 chunks). Nous n'avons lu que le texte de ce document.
- **Doublons dans le top 5 :** une même page web peut être rattachée à plusieurs claims (observé sur un exemple, `doc_33375_04` et `doc_41808_49`), et les chunks ne sont pas dédoublonnés. Cet effet n'est pas mesuré à l'échelle du corpus.
- **Anti-fuite :** aucune étiquette, `explanation`, `main_text` ni `sources` du dataset n'est envoyé au LLM. Les labels de test servent uniquement au calcul des métriques.
- **Comparaison avec l'article :** les scores BERT, SciBERT et BioBERT (Table 4 de l'article) sont transcrits dans `results/paper_results.csv`, non réentraînés. La comparaison reste **indicative** : nos fichiers contiennent 12 251 claims valides (9 804 / 1 214 / 1 233) contre 11 832 dans l'article (9 466 / 1 183 / 1 183), et nous n'avons pas identifié l'origine de cet écart. De plus, la ligne « Total » de la Table 2 de l'article n'est pas cohérente avec la somme de ses lignes par site ; nous utilisons ces dernières.
- **Vérificateur de citations :** c'est une aide, pas une preuve médicale.
- **Ressources :** le reranker demande un téléchargement d'environ 1 Go et plusieurs Go de RAM libre ; le calcul des embeddings prend environ 45 min sur CPU. L'API du LLM implique un coût et une dépendance externe.

### Plan B

- Si le service LLM est indisponible : démonstration à partir des prédictions sauvegardées dans `results/`.
- Si le RAG pose problème : petit modèle d'inférence textuelle (NLI) sans génération.
- Si le reranker manque de mémoire : le désactiver (`RERANK_ENABLED = False`, valeur par défaut).

## Répartition du travail

- **(@julianapgir) :** Partie 1 (chargement et inspection des données, chunking, embeddings, ChromaDB, BM25, recherche hybride, reranking, tests de recherche, notebook d'analyse).
- **(@caro04lin) :** Partie 2 (client LLM, prompts et schémas, baseline, RAG, vérification des citations, abstention, métriques, expériences, CLI).
- **Tâches communes :** contrat d'interface (C.0) et intégration (C.1).
- **Collaboration :** un seul fork partagé, chaque membre ne modifie que les fichiers de sa partie, `git pull` avant chaque session, commits réguliers, suivi dans `Tracking_Plan.md`.

## Licence et références

- **Code :** licence MIT (dépôt du cours). Chaque groupe reste responsable des licences des modèles, données et bibliothèques utilisés.
- **Données :** PUBHEALTH (MIT License), non redistribuées dans ce dépôt.
- **Modèles :** `BAAI/bge-small-en-v1.5` et `BAAI/bge-reranker-base` ([licences à vérifier]) ; LLM [à compléter].
- **Référence :** Kotonya & Toni, *Explainable Automated Fact-Checking for Public Health Claims*, EMNLP 2020 (https://arxiv.org/abs/2010.09926).
- **Ressources du cours :** CoursIA (séries GenAI texte, RAG et GraphRAG).
