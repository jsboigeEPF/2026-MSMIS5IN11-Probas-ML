# Données — PUBHEALTH

## Source
PUBHEALTH (Kotonya & Toni, EMNLP 2020) : 11 832 affirmations de santé publique
avec label de véracité (true, false, mixture, unproven) et explication rédigée
par des journalistes. https://arxiv.org/abs/2010.09926

## Fichiers nécessaires
- `train.tsv`, `dev.tsv`, `test.tsv`
- `PUBHEALTH_EVIDENCE_DOCS/` : 4 200 fichiers `doc_<CLAIM_ID>_<N>.txt`

## Emplacement
```text
data/pubhealth/train.tsv, dev.tsv, test.tsv
data/sources/PUBHEALTH_EVIDENCE_DOCS/doc_*.txt   (un seul niveau)
```

## Téléchargement
Dossier OneDrive du groupe : https://epfedu-my.sharepoint.com/:f:/g/personal/juliana_patinogiraldo_epfedu_fr/IgBjeFuy1L2QSabM5qwbWczvAaCvhiiZbhhMntBQ-VkYE1A?e=jOaszZ

Dépôt d'origine des auteurs : https://github.com/neemakot/Health-Fact-Checking

## Licence
PUBHEALTH est distribué sous licence MIT.

Les données ne sont pas redistribuées dans ce dépôt. Chaque utilisateur doit récupérer les fichiers à partir de la source d'origine ou du dossier partagé du groupe.

Référence : Kotonya, N. & Toni, F. (2020), Explainable Automated Fact-Checking for Public Health Claims.

## Non versionné
Les données brutes, `data/processed/` et `storage/` sont exclus par `.gitignore`.
Les fichiers de `data/processed/` et `storage/` sont régénérés par
`build_index()`.

## Limites connues
- Seuls 515 identifiants de claims ont des documents (≈ 5 % du jeu).
- 5 identifiants orphelins : 13890, 18462, 31214, 37294, 39553.
- Pages web brutes (menus inclus), 6 fichiers vides, 6 problèmes d'encodage.
- 583 documents sur 4 194 font moins de 150 caractères, dont 346 sont le même message de page Twitter.