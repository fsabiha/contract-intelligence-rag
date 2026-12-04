
import pandas as pd
import pickle

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load preprocessed dataset
df = pd.read_csv("preprocessed_contracts.csv")


# Convert each contract record into a document
documents = []

for _, row in df.iterrows():

    contract_text = f"""
    Contract ID: {row['contract_id']}

    Vendor Name: {row['vendor_name']}

    Category: {row['category']}

    Effective Date: {row['effective_date']}

    Expiration Date: {row['expiration_date']}

    Notice Period: {row['notice_period_days']} days

    Renewal Deadline: {row['renewal_deadline']}

    Auto Renewal: {row['auto_renew']}

    Annual Contract Value: {row['annual_value_usd']} USD

    Key Obligations:
    {row['key_obligation_summary']}

    Original Contract Clause:
    {row['source_clause_text']}
    """

    metadata = {
        "contract_id": str(row["contract_id"]),
        "vendor_name": str(row["vendor_name"]),
        "category": str(row["category"]),
        "expiration_date": str(row["expiration_date"]),
        "renewal_deadline": str(row["renewal_deadline"]),
        "auto_renew": str(row["auto_renew"]),
        "annual_value_usd": float(row["annual_value_usd"]),
    }

    document = Document(
        page_content=contract_text,
        metadata=metadata
    )

    documents.append(document)


print("Total documents created:", len(documents))


# Inspect first document
print("\nFirst document:")
print(documents[0].page_content)

print("\nMetadata:")
print(documents[0].metadata)


# Step 2: Split documents into chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)


chunks = text_splitter.split_documents(documents)


# Assign unique chunk IDs
for i, chunk in enumerate(chunks):

    chunk.metadata["chunk_id"] = i


print("\nTotal chunks created:", len(chunks))


# Display first chunk
print("\nFirst chunk:")
print(chunks[0].page_content)

print("\nChunk metadata:")
print(chunks[0].metadata)


# Save chunks
with open("contract_chunks.pkl", "wb") as f:

    pickle.dump(chunks, f)


print("\nDocument creation and chunking completed!")
