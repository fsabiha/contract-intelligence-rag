
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# Step 1: Load previously generated chunks

with open("contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Total chunks loaded:", len(chunks))


# Step 2: Load embedding model

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# Step 3: Extract text from chunks

texts = [
    chunk.page_content
    for chunk in chunks
]


# Step 4: Generate embeddings

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.asarray(
    embeddings,
    dtype="float32"
)

print("Embedding shape:", embeddings.shape)


# Step 5: Create FAISS index

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print("FAISS index created successfully!")

print("Total vectors stored:", index.ntotal)


# Step 6: Save FAISS index

faiss.write_index(
    index,
    "contract_faiss.index"
)


# Step 7: Save chunks for retrieval

with open("contract_chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)


print("FAISS index and chunks saved successfully!")


# Step 8: Test semantic search

query = "Which contracts have automatic renewal clauses?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
).astype("float32")


scores, indices = index.search(
    query_embedding,
    5
)


print("\nTop 5 Retrieved Contracts:\n")

for score, idx in zip(scores[0], indices[0]):

    if idx == -1:
        continue

    print("Similarity Score:", round(float(score), 4))

    print("Contract ID:",
          chunks[idx].metadata["contract_id"])

    print("Vendor:",
          chunks[idx].metadata["vendor_name"])

    print("Content:")
    print(chunks[idx].page_content)

    print("-" * 60)


print("\nEmbedding generation and FAISS indexing completed!")
