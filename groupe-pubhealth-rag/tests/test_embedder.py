import numpy as np

from src.retrieval.embedder import embed_documents, embed_query


def test_embedding_shape_and_norm():
    vecs = embed_documents(["Vaccines are safe.", "Garlic cures cancer."], show_progress=False)
    assert vecs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)


def test_query_is_close_to_relevant_passage():
    docs = embed_documents(
        ["Vaccines do not cause autism, studies show.", "The weather in Paris is rainy today."],
        show_progress=False,
    )
    q = embed_query("Do vaccines cause autism?")
    scores = docs @ q
    assert scores[0] > scores[1]