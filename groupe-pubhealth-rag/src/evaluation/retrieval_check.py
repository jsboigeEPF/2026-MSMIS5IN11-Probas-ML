"""P1.9 - Rappel de la recherche sur les claims de test avec documents."""
import pandas as pd

from src.ingestion.document_loader import get_test_claim_ids, load_claims, load_documents
from src.retrieval.hybrid_search import search


def own_document_recall(rerank: bool = False, top_k: int = 5) -> dict:
    """Part des claims de test (avec documents) dont un chunk du propre
    document figure dans le top_k. Ne touche à aucun label."""
    claims = load_claims("test")
    claims["claim_id"] = claims["claim_id"].str.zfill(5)
    docs = load_documents()
    with_docs = claims[claims["claim_id"].isin(set(docs["claim_id"]))]

    hits = 0
    for row in with_docs.itertuples(index=False):
        res = search(row.claim, rerank=rerank, top_k=top_k)
        if any(r.document_id.startswith(f"doc_{row.claim_id}_") for r in res):
            hits += 1
    n = len(with_docs)
    return {"claims": n, "hits": hits, "recall": hits / n if n else 0.0,
            "rerank": rerank, "top_k": top_k}


def no_test_leak_check(top_k: int = 5) -> int:
    """Vérifie que l'exclusion fonctionne : doit retourner 0."""
    test_ids = get_test_claim_ids()
    claims = load_claims("test").head(20)
    leaks = 0
    for claim in claims["claim"]:
        res = search(claim, top_k=top_k, exclude_claim_ids=test_ids)
        leaks += sum(1 for r in res if r.document_id.split("_")[1] in test_ids)
    return leaks


if __name__ == "__main__":
    print("full, sans rerank :", own_document_recall(rerank=False))
    print("full, avec rerank :", own_document_recall(rerank=True))
    print("fuites no_test    :", no_test_leak_check())