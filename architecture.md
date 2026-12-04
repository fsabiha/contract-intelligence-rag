# Contract Intelligence RAG --- Architecture Notes

## 1. System Purpose

The application supports two complementary ways to query a contract
dataset:

1.  **Structured lookup:** deterministic filtering over
    `reconciled_contracts.csv`.
2.  **RAG question answering:** retrieve relevant contract passages and
    use Azure OpenAI to compose an answer grounded in those passages.

The Streamlit application is the user-facing layer that routes supported
questions to the appropriate path.

## 2. High-Level Architecture

``` mermaid
flowchart TD
    U[User question] --> UI[Streamlit interface]
    UI --> R{Question routing}
    R -->|Structured query| S[Structured filters]
    S --> CSV[reconciled_contracts.csv]
    CSV --> SR[Matching records and source clauses]
    R -->|Natural-language clause question| H[Hybrid retrieval]
    H --> V[FAISS semantic search]
    H --> B[BM25 keyword search]
    V --> F[RRF fusion]
    B --> F
    F --> X[Cross-Encoder reranking]
    X --> C[Top relevant passages]
    C --> L[Azure OpenAI]
    L --> A[Evidence-grounded answer]
    SR --> UI
    A --> UI
```

## 3. Data Preparation

The source dataset contains 108 synthetic contract records.

-   Original source:
    `Data/ecommerce_computer_accessories_contracts_108_rows.csv`
-   Cleaned output: `preprocessed_contracts.csv`
-   Reconciled output: `reconciled_contracts.csv`

The preprocessing stage prepares fields such as contract identifiers,
vendor details, dates, notice periods, renewal metadata, and clause text
for downstream processing.

The reconciliation stage compares renewal metadata with source-clause
evidence and records reviewed values. A conflict flag should be retained
where the metadata and clause evidence disagree.

## 4. Document Creation and Chunking

Contract text is converted into document objects with metadata such as:

-   `contract_id`
-   `vendor`
-   `category`
-   `expiration_date`
-   `renewal_deadline`
-   `auto_renew`
-   `annual_value_usd`
-   `chunk_id`

The text splitter uses approximately:

-   Chunk size: 500 characters
-   Chunk overlap: 100 characters

Overlap helps preserve context when a clause crosses a chunk boundary.
The resulting chunks are saved in `contract_chunks.pkl`.

## 5. Embedding and Vector Search

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`.

-   Embeddings are normalized.
-   Vectors are stored as float32.
-   FAISS uses an inner-product index with 384-dimensional vectors.
-   The index is saved as `contract_faiss.index`.

Semantic search can retrieve conceptually related passages even when the
query does not use exactly the same wording as the contract.

## 6. BM25 Keyword Search

BM25 provides a complementary lexical retrieval path. It is useful when
a query contains exact terms, names, dates, clause wording, or
domain-specific phrases.

## 7. Hybrid Retrieval and RRF

The hybrid retriever obtains candidate passages from semantic search and
BM25, then combines their rankings using Reciprocal Rank Fusion.

RRF uses a rank-based formula:

\[ RRF(d) = `\sum`{=tex}\_{r `\in `{=tex}R}
`\frac{1}{k + rank_r(d)}`{=tex} \]

In this project, `k = 60`.

RRF combines rankings from different retrieval methods. Its score is not
a probability or a model confidence percentage.

## 8. Cross-Encoder Reranking

The Cross-Encoder model `cross-encoder/ms-marco-MiniLM-L-6-v2` scores
each query-passage pair and reranks the candidate passages. The
application uses the top five passages for answer generation.

Cross-Encoder scores are relevance scores and should not be described as
calibrated confidence values.

## 9. Azure OpenAI Answer Generation

The selected passages are supplied to Azure OpenAI as evidence. The
prompt instructs the model to:

-   Answer using the supplied contract evidence.
-   Avoid inventing contract IDs, dates, clause numbers, or notice
    periods.
-   Identify when the retrieved evidence does not contain an answer.
-   Distinguish automatic renewal from renewal proposals or other
    extension language.
-   Surface contradictions rather than silently resolving them.
-   Avoid presenting a small top-k retrieval set as an exhaustive result
    across all contracts.

Azure credentials are read from environment variables in `.env`. The key
must never be committed to source control.

## 10. Structured Query Path

The current UI supports selected deterministic lookups, including:

-   Contracts expiring in 2027.
-   Contracts with an exact 90-day notice period.
-   Contracts marked as verified automatic-renewal records.

These lookups use the reconciled CSV rather than asking the language
model to count records. This is more appropriate for exact record
filtering and counts.

The current routing is keyword-based and should be treated as a limited
first version. An intent classifier or explicit query parser would make
it more robust.

## 11. Evaluation

The retrieval evaluation script reports:

-   Precision@5
-   Recall@5
-   MRR@5
-   Hit Rate@5

These metrics assess whether relevant labelled passages appear in the
retrieved results and how highly they are ranked. Evaluation quality
depends on the coverage and correctness of the labelled test set.

## 12. Known Limitations

-   Synthetic dataset; results do not establish performance on real
    enterprise contracts.
-   Metadata and source clauses can disagree.
-   Keyword-based query routing may misclassify questions.
-   Top-five RAG retrieval is not exhaustive.
-   Generated answers require source verification.
-   The application is a local portfolio project; it has not been
    represented as a production deployment.

## 13. Suggested Next Engineering Steps

1.  Add a more robust structured-query parser and explicit routing
    tests.
2.  Add a conflict-review report with source clause excerpts.
3.  Add contract-level retrieval coverage tests.
4.  Evaluate answer faithfulness and citation correctness.
5.  Add authentication, authorization, audit logging, and monitoring
    before handling confidential contracts.
6.  Add deployment only after security, reliability, and cost controls
    are designed.
