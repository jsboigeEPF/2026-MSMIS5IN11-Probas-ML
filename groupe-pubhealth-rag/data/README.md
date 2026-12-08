# Data

Ce projet utilise exclusivement le jeu de données PUBHEALTH et les documents de preuves associés. Les données ne sont pas versionnées dans ce dépôt.

## Provenance

PUBHEALTH (Kotonya & Toni, EMNLP 2020) : 11 832 affirmations de santé publique, chacune avec un label de véracité (`true`, `false`, `mixture`, `unproven`) et une explication rédigée par des journalistes.

- Article : https://arxiv.org/abs/2010.09926
- Dépôt des auteurs : https://github.com/neemakot/Health-Fact-Checking

## Fichiers nécessaires

```text
data/
├── pubhealth/
│   ├── train.tsv
│   ├── dev.tsv
│   └── test.tsv
├── sources/
│   └── PUBHEALTH_EVIDENCE_DOCS/
│       └── doc_<CLAIM_ID>_<N>.txt     (4 200 fichiers, un seul niveau)
└── processed/                         (généré localement)
    ├── chunks.jsonl
    └── chunk_embeddings.npy
```

- `train.tsv`, `dev.tsv`, `test.tsv` : affirmations, labels et métadonnées.
- `doc_<CLAIM_ID>_<N>.txt` : pages web de preuves rattachées à un claim précis. Elles forment le corpus de la recherche hybride (BM25, ChromaDB, RRF).

## Obtention des données

Il n'y a pas de script de téléchargement : les membres du groupe récupèrent les fichiers depuis le dossier OneDrive partagé (lien dans le `README.md` principal) et les placent comme ci-dessus.

## Licence

Licence de PUBHEALTH : à vérifier avant la remise. Par prudence, les données ne sont pas redistribuées dans ce dépôt.

## Exclus du dépôt

Ces éléments sont dans `.gitignore` :

- `data/pubhealth/`
- `data/sources/`
- `data/processed/`
- `storage/` (index ChromaDB et BM25)

## Reconstruction locale

Une fois les données en place, depuis `groupe-pubhealth-rag/` :

```powershell
python -c "from src.ingestion.indexer import build_index; build_index()"
```

Si `data/processed/chunks.jsonl` et `chunk_embeddings.npy` sont présents, les embeddings ne sont pas recalculés (1 à 2 minutes). Sinon, comptez environ 1 h 15 sur CPU.

## Limites connues

- Seuls 515 identifiants de claims ont des documents (environ 5 % du jeu) ; 63 claims de test seulement.
- 5 identifiants orphelins (`13890`, `18462`, `31214`, `37294`, `39553`) ont des documents mais aucun claim valide.
- Les documents sont des pages web brutes (menus inclus), sans titre ni URL. 6 fichiers sont vides et 6 présentent des problèmes d'encodage.
- Les TSV contiennent des lignes parasites, écartées au chargement (voir le `README.md` principal).