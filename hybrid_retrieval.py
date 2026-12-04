
import pickle
import re
import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# STEP 1: Load contract chunks
# --------------------------------------------------

with open("contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)


# --------------------------------------------------
# STEP 2: Load FAISS index
# --------------------------------------------------

index = faiss.read_index("contract_faiss.index")


# --------------------------------------------------
# STEP 3: Load embedding model
# --------------------------------------------------

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# STEP 4: Initialize BM25
# --------------------------------------------------

def tokenize(text):
    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


tokenized_docs = [
    tokenize(chunk.page_content)
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_docs)


# --------------------------------------------------
# STEP 5: Hybrid retrieval function
# --------------------------------------------------

def hybrid_search(query, top_k=5):

    if not query or not query.strip():
        return []

    if top_k <= 0:
        return []

    # FAISS semantic search
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    search_k = min(10, index.ntotal)

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        search_k
    )

    # BM25 keyword search
    query_tokens = tokenize(query)

    keyword_scores = bm25.get_scores(query_tokens)

    keyword_indices = np.argsort(
        keyword_scores
    )[::-1][:10]

    # --------------------------------------------------
    # STEP 6: Reciprocal Rank Fusion (RRF)
    # --------------------------------------------------

    rrf_scores = {}

    k = 60

    # Add FAISS rankings
    for rank, idx in enumerate(
        semantic_indices[0],
        start=1
    ):

        if idx == -1:
            continue

        idx = int(idx)

        rrf_scores[idx] = (
            rrf_scores.get(idx, 0)
            + 1 / (k + rank)
        )

    # Add BM25 rankings
    for rank, idx in enumerate(
        keyword_indices,
        start=1
    ):

        if keyword_scores[idx] <= 0:
            continue

        idx = int(idx)

        rrf_scores[idx] = (
            rrf_scores.get(idx, 0)
            + 1 / (k + rank)
        )

    # --------------------------------------------------
    # STEP 7: Sort combined results
    # --------------------------------------------------

    ranked_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # --------------------------------------------------
    # STEP 8: Return top results
    # --------------------------------------------------

    results = []

    for idx, score in ranked_results[:top_k]:

        metadata = chunks[idx].metadata

        results.append({
            "chunk_index": idx,
            "rrf_score": score,
            "contract_id": metadata.get("contract_id", "Unknown"),
            "vendor_name": metadata.get("vendor_name", "Unknown"),
            "content": chunks[idx].page_content
        })

    return results


# --------------------------------------------------
# STEP 9: Test hybrid retrieval
# --------------------------------------------------

if __name__ == "__main__":

    query = "Which contracts have automatic renewal clauses?"

    results = hybrid_search(query, top_k=5)

    print("\nHYBRID RETRIEVAL RESULTS\n")

    for result in results:

        print("Contract ID:", result["contract_id"])
        print("Vendor:", result["vendor_name"])
        print("RRF Score:", round(result["rrf_score"], 5))
        print("Content:", result["content"])
        print("-" * 60)

    print("\nHybrid retrieval completed successfully!")
