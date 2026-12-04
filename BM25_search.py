
import pickle
import re

from rank_bm25 import BM25Okapi


# Step 1: Load contract chunks

with open("contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Total chunks loaded:", len(chunks))


# Step 2: Create tokenizer

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# Step 3: Tokenize all documents

tokenized_docs = [
    tokenize(chunk.page_content)
    for chunk in chunks
]


# Step 4: Create BM25 model

bm25 = BM25Okapi(tokenized_docs)

print("BM25 model created successfully!")


# Step 5: Define search function

def bm25_search(query, top_k=5):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1]

    results = []

    for idx in ranked_indices:

        if scores[idx] <= 0:
            continue

        results.append({
            "chunk_index": int(idx),
            "score": float(scores[idx]),
            "contract_id": chunks[idx].metadata["contract_id"],
            "vendor_name": chunks[idx].metadata["vendor_name"],
            "content": chunks[idx].page_content
        })

        if len(results) == top_k:
            break

    return results


# Step 6: Test BM25

query = "Which contracts have automatic renewal clauses?"

results = bm25_search(query, top_k=5)


print("\nBM25 Search Results:\n")

for result in results:

    print("Contract ID:", result["contract_id"])

    print("Vendor:", result["vendor_name"])

    print("BM25 Score:", round(result["score"], 4))

    print("Content:", result["content"])

    print("-" * 60)


print("BM25 search completed!")
