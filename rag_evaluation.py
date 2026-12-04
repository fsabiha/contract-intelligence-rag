
import pandas as pd
import re

from hybrid_retrieval import hybrid_search
from reranking import rerank_results


# --------------------------------------------------
# 1. LOAD DATA AND PREPARE GROUND TRUTH
# --------------------------------------------------

df = pd.read_csv("reconciled_contracts.csv")

df["expiration_date"] = pd.to_datetime(
    df["expiration_date"], errors="coerce"
)

df["notice_period_days"] = pd.to_numeric(
    df["notice_period_days"], errors="coerce"
)

df["auto_renew"] = (
    df["auto_renew"].astype(str).str.strip().str.lower()
)

df["auto_renew_verified"] = (
    df["auto_renew_verified"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Expected contract IDs based on structured fields
ground_truth = {
    "automatic_renewal": set(
        df.loc[
            df["auto_renew_verified"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["yes", "true", "1"]),
            "contract_id"
        ].astype(str)
    ),
    "90_day_notice": set(
        df.loc[
            df["notice_period_days"] == 90,
            "contract_id"
        ].astype(str)
    ),

    "expiring_2027": set(
        df.loc[
            df["expiration_date"].dt.year == 2027,
            "contract_id"
        ].astype(str)
    )
}


# --------------------------------------------------
# 2. EVALUATION QUESTIONS
# --------------------------------------------------

test_cases = [
    {
        "name": "Automatic renewal",
        "query": "Which contracts have automatic renewal clauses?",
        "expected_ids": ground_truth["automatic_renewal"]
    },
    {
        "name": "90 days notice",
        "query": "Which vendors require exactly 90 days advance notice?",
        "expected_ids": ground_truth["90_day_notice"]
    },
    {
        "name": "Contracts expiring in 2027",
        "query": "Which contracts expire in 2027?",
        "expected_ids": ground_truth["expiring_2027"]
    }
]


# --------------------------------------------------
# 3. EVALUATION METRICS
# --------------------------------------------------

def precision_at_k(retrieved, expected, k=5):

    retrieved = retrieved[:k]

    relevant = len(set(retrieved) & expected)

    return relevant / k


def recall_at_k(retrieved, expected, k=5):

    if not expected:
        return 0.0

    retrieved = retrieved[:k]

    relevant = len(set(retrieved) & expected)

    return relevant / len(expected)


def reciprocal_rank(retrieved, expected,k=5):
    
    retrieved = retrieved[:k]

    for rank, contract_id in enumerate(retrieved, start=1):

        if contract_id in expected:
            return 1 / rank

    return 0.0


def hit_rate_at_k(retrieved, expected, k=5):

    retrieved = retrieved[:k]

    return int(bool(set(retrieved) & expected))


# --------------------------------------------------
# 4. REMOVE DUPLICATE CONTRACT IDS
# --------------------------------------------------

def unique_contract_ids(results):

    ids = []
    seen = set()

    for result in results:

        contract_id = str(result["contract_id"])

        if contract_id not in seen:
            ids.append(contract_id)
            seen.add(contract_id)

    return ids


# --------------------------------------------------
# 5. EVALUATE ONE RETRIEVAL METHOD
# --------------------------------------------------

def evaluate_method(retriever, query, expected_ids, k=5):

    results = retriever(query)

    retrieved_ids = unique_contract_ids(results)

    return {
        "precision": precision_at_k(
            retrieved_ids, expected_ids, k
        ),

        "recall": recall_at_k(
            retrieved_ids, expected_ids, k
        ),

        "mrr": reciprocal_rank(
            retrieved_ids, expected_ids
        ),

        "hit_rate": hit_rate_at_k(
            retrieved_ids, expected_ids, k
        ),

        "retrieved_ids": retrieved_ids[:k]
    }


# --------------------------------------------------
# 6. RETRIEVAL FUNCTIONS
# --------------------------------------------------

def hybrid_retriever(query):

    return hybrid_search(query, top_k=10)


def reranked_retriever(query):

    return rerank_results(query, top_k=10)


# --------------------------------------------------
# 7. RUN EVALUATION
# --------------------------------------------------

hybrid_scores = []
reranked_scores = []

print("\n" + "=" * 65)
print("CONTRACT RAG EVALUATION")
print("=" * 65)

for test in test_cases:

    query = test["query"]
    expected_ids = test["expected_ids"]

    print("\nQUESTION:", query)
    print("Expected relevant contracts:", len(expected_ids))

    if not expected_ids:
        print("No ground-truth contracts found. Skipping.")
        continue

    # Evaluate hybrid retrieval
    hybrid = evaluate_method(
        hybrid_retriever, query, expected_ids
    )

    # Evaluate reranked retrieval
    reranked = evaluate_method(
        reranked_retriever, query, expected_ids
    )

    hybrid_scores.append(hybrid)
    reranked_scores.append(reranked)

    print("\nHYBRID RETRIEVAL")
    print("Retrieved IDs:", hybrid["retrieved_ids"])
    print("Precision@5:", round(hybrid["precision"], 4))
    print("Recall@5:", round(hybrid["recall"], 4))
    print("MRR:", round(hybrid["mrr"], 4))
    print("Hit Rate@5:", hybrid["hit_rate"])

    print("\nCROSS-ENCODER RERANKING")
    print("Retrieved IDs:", reranked["retrieved_ids"])
    print("Precision@5:", round(reranked["precision"], 4))
    print("Recall@5:", round(reranked["recall"], 4))
    print("MRR:", round(reranked["mrr"], 4))
    print("Hit Rate@5:", reranked["hit_rate"])

    print("\n" + "-" * 65)


# --------------------------------------------------
# 8. CALCULATE AVERAGE METRICS
# --------------------------------------------------

def average_metrics(scores):

    if not scores:
        return {}

    return {
        metric: sum(item[metric] for item in scores) / len(scores)
        for metric in [
            "precision",
            "recall",
            "mrr",
            "hit_rate"
        ]
    }


hybrid_average = average_metrics(hybrid_scores)
reranked_average = average_metrics(reranked_scores)


print("\n" + "=" * 65)
print("FINAL AVERAGE METRICS")
print("=" * 65)

print("\nHYBRID RETRIEVAL")

for metric, value in hybrid_average.items():
    print(metric.upper(), ":", round(value, 4))


print("\nCROSS-ENCODER RERANKING")

for metric, value in reranked_average.items():
    print(metric.upper(), ":", round(value, 4))


print("\nEvaluation completed!")


print("\nCHECKING RENEWAL DATA CONSISTENCY")

negative_clause = re.compile(
    r"\b(no automatic renewal|does not auto(?:matically)? renew|does not renew)\b",
    re.IGNORECASE
)

for _, row in df.iterrows():

    clause = str(row["source_clause_text"])
    metadata = row["auto_renew_verified"]

    if metadata in ["yes", "true", "1"] and negative_clause.search(clause):

        print(
            "POTENTIAL CONFLICT:",
            row["contract_id"],
            "| Metadata says YES, clause says NO"
        )

# --------------------------------------------------
# 9. INSPECT POTENTIAL DATA CONFLICTS
# --------------------------------------------------

conflict_ids = [
    "ECM-013",
    "ECM-040",
    "ECM-042",
    "ECM-044",
    "ECM-046",
    "ECM-048",
    "ECM-060",
    "ECM-101"
]

print("\n" + "=" * 65)
print("DETAILED DATA CONFLICT INSPECTION")
print("=" * 65)

conflicts = df[df["contract_id"].isin(conflict_ids)]

for _, row in conflicts.iterrows():

    print("\nContract ID:", row["contract_id"])
    print("Vendor:", row["vendor_name"])
    print("Metadata auto_renew:", row["auto_renew"])
    print("Original metadata:", row["auto_renew_metadata"])
    print("Verified metadata:", row["auto_renew_verified"])
    print("Original source clause:")
    print(row["source_clause_text"])
    print("-" * 65)
