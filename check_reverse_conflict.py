
import pandas as pd

df = pd.read_csv("reconciled_contracts.csv")

contract_id = "ECM-044"

row = df[df["contract_id"] == contract_id]

if not row.empty:
    print("Contract:", contract_id)
    print("Vendor:", row.iloc[0]["vendor_name"])
    print("Original metadata:", row.iloc[0]["auto_renew_metadata"])
    print("Verified metadata:", row.iloc[0]["auto_renew_verified"])
    print("Original clause:")
    print(row.iloc[0]["source_clause_text"])
else:
    print("Contract not found")
