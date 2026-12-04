# Contract Intelligence RAG System

## Project Overview

A local portfolio project that combines Retrieval-Augmented Generation
(RAG) with structured contract queries to help users search and
understand contract information.

The system works with a synthetic dataset of 108 e-commerce and
computer-accessories contracts. Users can ask natural-language questions
through a Streamlit interface. Structured questions are answered from
the reconciled CSV dataset, while clause-based questions use a hybrid
retrieval pipeline and Azure OpenAI to generate evidence-grounded
answers.

## Business Problem

Reviewing multiple vendor contracts manually can make it difficult to
identify renewal terms, notice periods, expiry dates, and relevant
clauses. This project demonstrates how contract information can be
searched using both structured filters and natural-language retrieval.

## Key Features

-   Search contract records using natural-language questions.
-   Filter contracts by verified automatic-renewal status.
-   Find contracts with an exact 90-day notice period.
-   Identify contracts expiring in 2027.
-   Retrieve relevant clauses using semantic and keyword search.
-   Combine retrieval results using Reciprocal Rank Fusion (RRF).
-   Rerank retrieved passages with a Cross-Encoder.
-   Generate grounded answers using Azure OpenAI.
-   Display matching records and source-clause text in Streamlit.

## Dataset

-   108 synthetic contract records.
-   Source CSV:
    `Data/ecommerce_computer_accessories_contracts_108_rows.csv`
-   Processed and reconciled data: `reconciled_contracts.csv`

The dataset is synthetic and is intended for learning and portfolio
demonstration, not legal advice or production contract decisions.

## Architecture

``` mermaid
flowchart TD
    A[Contract CSV: 108 records] --> B[Preprocessing and cleaning]
    B --> C[Document creation and chunking]
    C --> D[Sentence Transformer embeddings]
    D --> E[FAISS vector index]
    C --> F[BM25 keyword index]
    E --> G[Hybrid retrieval]
    F --> G
    G --> H[Reciprocal Rank Fusion]
    H --> I[Cross-Encoder reranking]
    I --> J[Azure OpenAI answer generation]
    K[Reconciled CSV] --> L[Structured query filters]
    M[Streamlit UI] --> N{Question type}
    N -->|Structured lookup| L
    N -->|Clause explanation| G
    J --> O[Grounded answer]
    L --> P[Filtered contract records]
    O --> Q[Streamlit response]
    P --> Q
```

## Technology Stack

-   Python
-   Pandas
-   LangChain document utilities
-   Sentence Transformers: `sentence-transformers/all-MiniLM-L6-v2`
-   FAISS for vector similarity search
-   BM25 for keyword retrieval
-   Reciprocal Rank Fusion for combining retrieval rankings
-   Cross-Encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`
-   Azure OpenAI for answer generation
-   Streamlit for the user interface

## Project Pipeline

1.  **Preprocessing:** Load the source CSV, inspect and clean the data,
    handle missing or inconsistent values, and save the processed
    dataset.
2.  **Document creation:** Convert contract text into LangChain
    documents with contract metadata. Split text into chunks of
    approximately 500 characters with 100 characters of overlap.
3.  **Embeddings:** Generate vector embeddings using `all-MiniLM-L6-v2`.
4.  **Vector indexing:** Store normalized embeddings in a FAISS
    inner-product index.
5.  **Keyword retrieval:** Use BM25 to find passages based on matching
    terms.
6.  **Hybrid retrieval:** Retrieve candidates from FAISS and BM25 and
    combine rankings with RRF (k=60).
7.  **Reranking:** Use a Cross-Encoder to rerank candidate passages and
    select the most relevant results.
8.  **Answer generation:** Pass the selected evidence to Azure OpenAI
    with instructions to answer from the retrieved context and avoid
    unsupported claims.
9.  **Structured queries:** Use the reconciled CSV for supported
    record-level filters, such as expiry year and notice period.
10. **User interface:** Streamlit presents the question input, answer,
    matching records, and source clauses.

## Setup

### 1. Clone or download the project

Open PowerShell in the project folder:

``` powershell
cd C:\Users\Home\Desktop\Brewery_contract
```

### 2. Activate the virtual environment

``` powershell
.\.ven\Scripts\Activate.ps1
```

### 3. Install dependencies

If a `requirements.txt` file is available:

``` powershell
pip install -r requirements.txt
```

Otherwise, install the packages used by the project and ensure the
versions match your local environment.

### 4. Configure Azure OpenAI

Create a `.env` file in the project root. Add your own Azure OpenAI
values:

``` env
AZURE_OPENAI_ENDPOINT=your_azure_endpoint
AZURE_OPENAI_API_KEY=your_azure_api_key
AZURE_OPENAI_DEPLOYMENT=your_deployment_name
```

Never commit `.env` or expose API keys in GitHub. Add `.env` to
`.gitignore`.

### 5. Run the Streamlit application

From the project root, with the virtual environment active:

``` powershell
streamlit run streamlit_app.py
```

Open the local URL shown in the terminal, usually:

``` text
http://localhost:8501
```

## Example Questions

-   Which contracts expire in 2027?
-   Which vendors require exactly 90 days advance notice?
-   Which contracts have verified automatic renewal?
-   Explain the automatic renewal clause and notice requirements.

The first three examples are supported structured lookups in the current
application. Clause explanations use the RAG pipeline.

## Evaluation

The project includes an evaluation script that measures retrieval
quality using:

-   Precision@5
-   Recall@5
-   Mean Reciprocal Rank (MRR@5)
-   Hit Rate@5

These metrics evaluate retrieval against the available labelled test
examples. They do not by themselves establish legal correctness or
production readiness.

## Important Design Notes and Limitations

-   The dataset is synthetic.
-   Structured lookup results depend on the reconciled metadata fields.
-   Some source clauses and metadata fields may disagree. Such
    discrepancies should be treated as data-quality or review flags, not
    silently ignored.
-   RAG answers depend on the quality and coverage of retrieved
    passages. Top-five retrieval results are not an exhaustive search of
    every contract.
-   Cross-Encoder scores are relevance scores, not calibrated confidence
    percentages.
-   RRF scores are ranking-fusion scores, not probabilities.
-   Azure OpenAI calls may incur usage charges. Local preprocessing,
    embeddings, FAISS, BM25, reranking, and structured filtering run
    locally after required models and packages are installed.
-   This project is a local portfolio demonstration, not a deployed
    production service or a substitute for legal review.

## Security

-   Keep API keys in environment variables.
-   Do not upload `.env` to source control.
-   Avoid placing confidential or personally identifiable contract data
    into an external model service unless approved by the relevant
    organization.
-   Review generated answers against the original contract before making
    business or legal decisions.

## Future Improvements

-   Add more robust intent classification for structured versus RAG
    questions.
-   Add filters for vendor, category, contract value, and renewal
    deadline.
-   Improve conflict review and audit reporting for metadata versus
    source clauses.
-   Add automated retrieval and answer evaluation with a larger labelled
    test set.
-   Add authentication, access controls, logging, and monitoring before
    any real deployment.

## Author

Developed as a learning and portfolio project to demonstrate data
processing, hybrid search, retrieval reranking, grounded GenAI answers,
and a Streamlit interface.
