
import pandas as pd
from answer_generation import generate_answer
from input_guard import validate_input

CSV_PATH = "reconciled_contracts.csv"


# Load reconciled contract data
def load_contracts():
    df = pd.read_csv(CSV_PATH)

    df["expiration_date"] = pd.to_datetime(
        df["expiration_date"], errors="coerce"
    )

    df["notice_period_days"] = pd.to_numeric(
        df["notice_period_days"], errors="coerce"
    )

    df["auto_renew_verified"] = (
        df["auto_renew_verified"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return df


# Display structured query results
def display_results(df, title):

    print(f"\n{title}")
    print("=" * 70)

    if df.empty:
        print("No matching contracts found.")
        return

    print("Total matching contracts:", len(df))

    for _, row in df.iterrows():

        print("\nContract ID:", row.get("contract_id"))
        print("Vendor:", row.get("vendor_name"))

        print(
            "Expiration:",
            row["expiration_date"].date()
            if pd.notna(row["expiration_date"])
            else "Not available"
        )

        print("Notice Period:", row.get("notice_period_days"), "days")
        print("Auto Renewal:", row.get("auto_renew_verified"))

        clause = row.get("source_clause_text", "")

        if pd.notna(clause) and str(clause).strip():
            print("Source Clause:", str(clause)[:350])

        print("-" * 70)


# Handle structured questions
def handle_structured_query(question, df):

    q = question.lower()

    # Contracts with verified automatic renewal
    if "automatic renewal" in q or "auto-renew" in q:

        result = df[
            df["auto_renew_verified"].isin(["yes", "true", "1"])
        ].copy()

        # Apply notice-period filter if requested
        if "90 days" in q or "90-day" in q:
            result = result[result["notice_period_days"] == 90]

        # Apply expiry-year filter if requested
        if "2027" in q and ("expire" in q or "expiration" in q):
            result = result[
                result["expiration_date"].dt.year == 2027
            ]

        display_results(result, "AUTOMATIC RENEWAL CONTRACTS")
        return True

    # Contracts requiring exactly 90 days' notice
    if "90 days" in q or "90-day" in q:

        result = df[
            df["notice_period_days"] == 90
        ].copy()

        display_results(
            result,
            "CONTRACTS REQUIRING 90 DAYS NOTICE"
        )

        return True

    # Contracts expiring in 2027
    if "2027" in q and ("expire" in q or "expiration" in q):

        result = df[
            df["expiration_date"].dt.year == 2027
        ].copy()

        display_results(
            result,
            "CONTRACTS EXPIRING IN 2027"
        )

        return True

    return False


# Main application
def main():

    print("\nCONTRACT INTELLIGENCE - RAG APPLICATION")
    print("=" * 70)

    df = load_contracts()

    print("Contracts loaded:", len(df))
    print("\nAsk a question about your contracts.")
    print("Type 'exit' to close the application.")

    while True:

        question = input("\nEnter your question: ").strip()

        # Exit application
        if question.lower() in ["exit", "quit"]:
            print("\nClosing Contract Intelligence Application.")
            break

        # INPUT GATE: Validate user question
        try:
            question = validate_input(question)

        except ValueError as e:
            print("\nInput rejected:", str(e))
            continue

        try:

            # First try structured query
            handled = handle_structured_query(question, df)

            # Otherwise use RAG
            if not handled:

                print("\nSearching contract documents...")

                answer = generate_answer(question)

                print("\nGENERATED ANSWER")
                print("=" * 70)
                print(answer)

        except Exception as e:
            print("\nError:", str(e))


if __name__ == "__main__":
    main()
