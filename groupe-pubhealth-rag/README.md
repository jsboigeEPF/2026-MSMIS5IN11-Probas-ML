# Health Fact Checker — Vérification d'affirmations de santé avec citations

## Groupe

| Membre | Contribution principale |
|---|---|
| [Juliana PATINO GIRALDO] (@julianapgir) | Partie 1 : traitement des données, indexation et recherche hybride |
| [Caroline LIN] (@[caro04lin]) | Partie 2 : LLM, vérification des citations et évaluation |

## Sujet

- **Identifiant du catalogue :** E2 — Vérification d'affirmations de santé avec citations
- **Problématique :** les affirmations de santé circulent plus vite que leurs démentis. Comment classer une affirmation (vraie, fausse, mitigée, non vérifiable) en s'appuyant sur des passages de sources traçables, et comment s'abstenir quand les preuves manquent ?
- **MVP :** à partir du jeu PUBHEALTH (Kotonya & Toni, EMNLP 2020), recherche de passages dans un corpus de sources, puis classification par LLM avec citation obligatoire des passages utilisés. Nous comparons :
  1. **Baseline LLM** : l'affirmation est envoyée au LLM sans aucun document.
  2. **RAG hybride** : l'affirmation et les passages récupérés (ChromaDB + BM25 + fusion RRF, reranking optionnel) sont envoyés au LLM.
- **Baseline supervisé externe :** les résultats BERT/SciBERT de l'article sont transcrits dans `results/paper_results.csv`. Ces modèles ne sont ni réimplémentés ni réentraînés.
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
├── data/                  # non versionné (voir .gitignore)
│   ├── pubhealth/         # train.tsv, dev.tsv, test.tsv
│   ├── sources/PUBHEALTH_EVIDENCE_DOCS/   # doc_<CLAIM_ID>_<N>.txt
│   └── processed/         # données transformées
├── storage/               # index générés (non versionnés)
├── results/               # prédictions, métriques, paper_results.csv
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

La Partie 1 (données et moteur de recherche) et la Partie 2 (LLM, vérification, évaluation) sont développées en parallèle. Elles sont alignées par le contrat d'interface de `Architecture.md` (section 12) : `RetrievedChunk`, `search()`, `load_claims()` et `build_index()`. Tant que la Partie 1 n'est pas terminée, `search()` renvoie des passages factices (`filename="STUB"`).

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

- Embeddings : `BAAI/bge-small-en-v1.5` (à valider).
- Reranking : `BAAI/bge-reranker-base` (optionnel, à valider).
- LLM : OpenRouter, modele `deepseek/deepseek-v4.1-flash`.

## Installation

Prérequis : Python et Git. Python 3.12 ou 3.13 requis (torch et chromadb ne sont pas encore compatibles avec 3.15).

```powershell
git clone https://github.com/julianapgir/2026-MSMIS5IN11-Probas-ML.git
cd 2026-MSMIS5IN11-Probas-ML
python -m venv .venv
.venv\Scripts\Activate.ps1
cd groupe-pubhealth-rag
pip install -r requirements.txt
```

**Données (non versionnées) :** télécharger PUBHEALTH et les documents de preuves ([https://epfedu-my.sharepoint.com/:f:/g/personal/juliana_patinogiraldo_epfedu_fr/IgBjeFuy1L2QSabM5qwbWczvAaCvhiiZbhhMntBQ-VkYE1A?e=jOaszZ]) puis les placer ainsi :

- `data/pubhealth/train.tsv`, `dev.tsv`, `test.tsv`
- `data/sources/PUBHEALTH_EVIDENCE_DOCS/doc_*.txt` (4 200 fichiers, un seul niveau)

**Configuration :** copier `.env.example` vers `.env`, renseigner `KEY_OPENROUTER` et `OPENROUTER_MODEL`, puis garder `.env` local et non versionne.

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

Exemple déjà fonctionnel : charger un split sans fuite d'information.

```python
from src.ingestion.document_loader import load_claims

test = load_claims("test")                       # sans label, explanation, main_text, sources
test_eval = load_claims("test", with_labels=True)  # uniquement pour calculer les métriques
```

## Tests

Commande non interactive, depuis `groupe-pubhealth-rag/` :

```powershell
python -m pytest tests/ -v
```

Les tests de données sont ignorés (`skipped`) si les fichiers PUBHEALTH sont absents.

**Résultat actuel :** `tests/test_data.py` : 19 tests passés. Ils couvrent :

- le nombre de lignes valides par split (9 804 / 1 214 / 1 233) ;
- la validité des labels et l'absence de doublons de `claim_id` ;
- l'absence de fuite (labels, `explanation`, `main_text`, `sources` retirés par défaut) ;
- les 4 200 documents, leurs noms et les 515 identifiants de claims ;
- les 5 identifiants orphelins ;
- les claims avec documents (403 / 44 / 63).

Les tests Part 2 couvrent le client OpenRouter, les schemas, la baseline, le RAG, la verification, les metriques, le comparateur et le CLI. Le test C.1 utilise la recherche reelle avec reponses LLM simulees; ses sorties ne sont pas des resultats d'experience.

## Données PUBHEALTH (inspection)

- **Colonnes :** `claim_id`, `claim`, `date_published`, `explanation`, `fact_checkers`, `main_text`, `sources`, `label`, `subjects`. `test.tsv` contient en plus un index parasite `Unnamed: 0`, ignoré.
- **Lignes parasites :** les TSV contiennent des fragments de champs longs. Nous gardons uniquement les lignes dont `label` ∈ {`true`, `false`, `mixture`, `unproven`} et dont `claim_id` est numérique (lu comme texte).
- - **Documents de preuves :** 4 194 documents chargés sur 4 200 (6 fichiers vides écartés). Les textes sont des pages web brutes (menus et éléments de navigation inclus), sans titre ni URL séparés. Leur longueur est très inégale (médiane d'environ 3 300 caractères, maximum d'environ 14,5 millions).

| Split | Lignes lues | Lignes valides | Écartées | Claims avec documents |
|---|---:|---:|---:|---:|
| train | 9 832 | 9 804 | 28 | 403 |
| dev | 1 221 | 1 214 | 7 | 44 |
| test | 1 235 | 1 233 | 2 | 63 |

- **Lien claim ↔ documents :** `CLAIM_ID` sur 5 chiffres (`zfill(5)`) ; l'indice `<N>` ne commence pas toujours à 00.
- **Couverture :** les 4 200 documents couvrent 515 identifiants de claims, soit environ 5 % du jeu.
- **Identifiants orphelins :** 5 identifiants (`13890`, `18462`, `31214`, `37294`, `39553`) ont des documents mais aucun claim valide dans les splits. Ils sont à examiner.
- **Chunking :** découpage par fenêtres de mots (350 mots ≈ 500 tokens, chevauchement de 55 mots ≈ 75 tokens, approximation sans tokenizer), garde-fou de 2 500 caractères par chunk. Les documents de plus de 50 000 caractères sont tronqués pour éviter qu'un seul document (jusqu'à 14,5 millions de caractères) domine l'index. Les paramètres sont dans `src/config.py`. Le texte des pages web n'est pas débarrassé de ses menus et éléments de navigation.
- **Résultat du chunking :** 22 454 chunks (longueur moyenne d'environ 2 000 caractères), 184 documents tronqués à 50 000 caractères.
- **Embeddings :** `BAAI/bge-small-en-v1.5` (384 dimensions, vecteurs normalisés). Préfixe de requête BGE pour les affirmations, aucun préfixe pour les passages. Les vecteurs sont stockés dans `data/processed/` (non versionné).

## Résultats et évaluation

**Statut : échantillon exploratoire exécuté.** La connexion OpenRouter fonctionne. E1, E2, E3 et E5 ont été exécutées sur les mêmes 10 claims de test avec documents. E4 et E6 restent à lancer : le poids du reranker `BAAI/bge-reranker-base` n'a pas pu être téléchargé depuis Hugging Face.

Les prompts utilisés pour les scores ci-dessous étaient en français. Les prompts du code sont maintenant en anglais pour s'aligner sur les claims et les preuves; les scores n'ont pas encore été recalculés après ce changement.

### Protocole prévu

Seuls 63 claims de test ont des documents. Deux configurations d'index sont comparées :

| Index | Contenu | Usage |
|---|---|---|
| `full` | les 4 200 documents | cas favorable : la source du claim est disponible |
| `no_test` | documents des claims de test retirés | cas honnête : aucune source exacte du claim |

| # | Système | Claims évalués | Index |
|---|---|---|---|
| E0 | BERT/SciBERT (article) | test complet | résultats transcrits |
| E1 | LLM seul | 1 233 (test complet) | aucun |
| E2 | LLM seul | 63 | aucun |
| E3 | RAG hybride sans reranking | 63 | `full` |
| E4 | RAG hybride avec reranking | 63 | `full` |
| E5 | RAG hybride sans reranking | 63 | `no_test` |
| E6 | RAG hybride avec reranking | 63 | `no_test` |

La différence E3/E4 contre E5/E6 sépare ce que le système réussit parce qu'il possède la source de ce qu'il réussit en raisonnant.

### Métriques

Accuracy, macro-F1, précision et rappel (par classe et en macro), Citation Support Rate (fidélité des citations) et taux d'abstention. Une abstention compte comme une prédiction incorrecte (lecture stricte, à confirmer) ; nous rapportons aussi l'accuracy sur les réponses non abstenues et la couverture.

### Résultats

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
- **Corpus non indépendant du benchmark :** les documents sont rattachés à des claims précis, y compris des claims de test, d'où l'index `no_test`.
- **Anti-fuite :** aucune étiquette, `explanation`, `main_text` ni `sources` du dataset n'est envoyé au LLM. Les labels de test servent uniquement au calcul des métriques.
- **Comparaison avec l'article :** les scores BERT/SciBERT sont transcrits, non réentraînés. La comparaison est indicative si le split, le filtrage ou le protocole diffèrent.
- **Vérificateur de citations :** c'est une aide, pas une preuve médicale.
- **Coût et dépendances externes :** appels à l'API du LLM (coût et disponibilité), téléchargement des modèles d'embedding et de reranking.

### Plan B

- Si le service LLM est indisponible : démonstration à partir des prédictions sauvegardées dans `results/`.
- Si le RAG pose problème : petit modèle d'inférence textuelle (NLI) sans génération.

## Répartition du travail

- **[Prénom Nom] (@julianapgir) :** Partie 1 (chargement et inspection des données, chunking, embeddings, ChromaDB, BM25, recherche hybride, reranking, tests de recherche).
- **[Prénom Nom de Caroline] (@[pseudo]) :** Partie 2 (client LLM, prompts et schémas, baseline, RAG, vérification des citations, abstention, métriques, expériences, CLI).
- **Tâches communes :** contrat d'interface (C.0) et intégration (C.1).
- **Collaboration :** un seul fork partagé, chaque membre ne modifie que les fichiers de sa partie, `git pull` avant chaque session, commits réguliers, suivi dans `Tracking_Plan.md`.

## Licence et références

- **Code :** licence MIT (dépôt du cours). Chaque groupe reste responsable des licences des modèles, données et bibliothèques utilisés.
- **Données :** PUBHEALTH ([licence à vérifier]), non redistribuées dans ce dépôt.
- **Modèles :** `BAAI/bge-small-en-v1.5` et `BAAI/bge-reranker-base` ([licences à vérifier]) ; LLM [à compléter].
- **Référence :** Kotonya & Toni, *Explainable Automated Fact-Checking for Public Health Claims*, EMNLP 2020 (https://arxiv.org/abs/2010.09926).
- **Ressources du cours :** CoursIA (séries GenAI texte, RAG et GraphRAG).
