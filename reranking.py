
from sentence_transformers import CrossEncoder
from hybrid_retrieval import hybrid_search

# Load Cross-Encoder model
print("Loading Cross-Encoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross-Encoder loaded successfully!")


def rerank_results(query, top_k=5):

    # Step 1: Retrieve candidates using hybrid search
    results = hybrid_search(query, top_k=10)

    if not results:
        print("No results found.")
        return []

    # Step 2: Prepare query-document pairs
    pairs = [
        [query, result["content"]]
        for result in results
    ]

    # Step 3: Calculate reranking scores
    scores = reranker.predict(pairs)

    # Step 4: Attach scores
    for result, score in zip(results, scores):
        result["rerank_score"] = float(score)

    # Step 5: Sort by reranking score
    reranked_results = sorted(
        results,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]


if __name__ == "__main__":

    query = "Which contract clauses mention automatic renewal?"

    results = rerank_results(query)

    print("\nRERANKED RESULTS")

    for result in results:

        print("\nContract ID:", result["contract_id"])
        print("Vendor:", result["vendor_name"])
        print("Rerank Score:", round(result["rerank_score"], 4))
        print("Clause:")
        print(result["content"])
        print("-" * 60)
