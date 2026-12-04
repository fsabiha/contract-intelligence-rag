
from hybrid_retrieval import hybrid_search

questions = [
    "Which contracts have automatic renewal clauses?",
    "Which vendors require 90 days advance notice?",
    "Which contracts expire in 2027?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    results = hybrid_search(question, top_k=5)

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")

        print("Contract ID:",
              result["contract_id"])

        print("Vendor:",
              result["vendor_name"])

        print("RRF Score:",
              round(result["rrf_score"], 5))

        print("Content:")
        print(result["content"])

        print("-" * 50)
