import streamlit as st
import pandas as pd

from answer_generation import generate_answer


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Contract Intelligence",
    page_icon="📄",
    layout="wide"
)

CSV_PATH = "reconciled_contracts.csv"


# --------------------------------------------------
# Load contract data
# --------------------------------------------------

@st.cache_data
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


# --------------------------------------------------
# Structured query handling
# --------------------------------------------------

def handle_structured_query(question, df):

    q = question.lower()

    result = df.copy()
    filters_applied = []

    # Automatic renewal filter
    if "automatic renewal" in q or "auto-renew" in q:

        result = result[
            result["auto_renew_verified"].isin(["yes", "true", "1"])
        ]

        filters_applied.append("Verified automatic renewal")

    # Notice-period filter
    if "90 days" in q or "90-day" in q:

        result = result[result["notice_period_days"] == 90]
        filters_applied.append("Exactly 90 days' notice")

    # Expiry-year filter
    if "2027" in q and ("expire" in q or "expiration" in q):

        result = result[result["expiration_date"].dt.year == 2027]
        filters_applied.append("Expiration in 2027")

    if filters_applied:
        return result, " | ".join(filters_applied)

    return None


# --------------------------------------------------
# Display structured results
# --------------------------------------------------

def show_results(result, title):

    st.subheader(title)

    st.metric("Matching contracts", len(result))

    if result.empty:
        st.info("No matching contracts found.")
        return

    display_columns = [
        "contract_id",
        "vendor_name",
        "expiration_date",
        "notice_period_days",
        "auto_renew_verified"
    ]

    st.dataframe(
        result[display_columns].rename(columns={
            "contract_id": "Contract ID",
            "vendor_name": "Vendor",
            "expiration_date": "Expiration Date",
            "notice_period_days": "Notice Period (Days)",
            "auto_renew_verified": "Verified Auto Renewal"
        }),
        use_container_width="stretch",
        hide_index=True
    )

    st.markdown("### Source contract clauses")

    for _, row in result.iterrows():

        contract_id = row.get("contract_id", "Unknown")
        vendor = row.get("vendor_name", "Unknown")

        with st.expander(f"{contract_id} — {vendor}"):

            st.write(
                "**Expiration:**",
                row["expiration_date"].date()
                if pd.notna(row["expiration_date"])
                else "Not available"
            )

            st.write(
                "**Notice period:**",
                row.get("notice_period_days"),
                "days"
            )

            st.write(
                "**Verified auto renewal:**",
                row.get("auto_renew_verified")
            )

            st.write("**Source clause:**")

            st.write(
                row.get("source_clause_text", "No clause available")
            )


# --------------------------------------------------
# Main Streamlit application
# --------------------------------------------------

def main():

    st.title("📄 Contract Intelligence")
    st.caption(
        "AI-powered contract search, renewal analysis and expiry monitoring"
    )

    try:
        df = load_contracts()

    except Exception as e:
        st.error(f"Could not load contract data: {e}")
        st.stop()

    # Sidebar
    st.sidebar.title("Contract Dashboard")

    st.sidebar.metric("Total Contracts", len(df))

    expiring_2027 = (
        df["expiration_date"].dt.year == 2027
    ).sum()

    st.sidebar.metric("Contracts Expiring in 2027", int(expiring_2027))

    auto_renew_count = df[
        df["auto_renew_verified"].isin(["yes", "true", "1"])
    ].shape[0]

    st.sidebar.metric("Verified Auto-Renewals", auto_renew_count)

    st.sidebar.markdown("---")
    st.sidebar.caption("Powered by Hybrid RAG + Azure OpenAI")

    # Dashboard overview
    st.subheader("Contract Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Contracts", len(df))
    col2.metric("Expiring in 2027", int(expiring_2027))
    col3.metric("Verified Auto-Renewals", auto_renew_count)

    st.markdown("---")

    # Question input
    st.subheader("Ask a Question About Your Contracts")

    st.write(
        "Ask about expiration dates, renewal terms, notice periods "
        "or specific contract clauses."
    )

    with st.form("contract_question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: Which contracts expire in 2027?"
        )

        submitted = st.form_submit_button("Search Contracts")

    if submitted:

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            try:

                structured_result = handle_structured_query(
                    question, df
                )

                if structured_result is not None:

                    result, title = structured_result

                    show_results(result, title)

                else:

                    st.subheader("AI-Generated Answer")

                    with st.spinner(
                        "Searching contract clauses and generating an answer..."
                    ):

                        answer = generate_answer(question)

                    st.markdown(answer)

            except Exception as e:

                st.error(f"An error occurred: {e}")

    st.markdown("---")

    st.caption(
        "Contract Intelligence | Structured Search + "
        "FAISS + BM25 + RRF + Cross-Encoder + Azure OpenAI"
    )


if __name__ == "__main__":
    main()