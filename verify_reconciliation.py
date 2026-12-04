
import pandas as pd

# Load the reconciled dataset
df = pd.read_csv("reconciled_contracts.csv")

# 1. Total number of records
print("\nTOTAL RECORDS:")
print(len(df))

# 2. Original auto-renewal metadata counts
print("\nORIGINAL METADATA COUNTS:")
print(df["auto_renew_metadata"].value_counts())

# 3. Verified auto-renewal counts
print("\nVERIFIED METADATA COUNTS:")
print(df["auto_renew_verified"].value_counts())

# 4. Total number of conflicts
print("\nTOTAL CONFLICTS:")
print(df["renewal_data_conflict"].sum())

# 5. Display all conflicting records
print("\nCONFLICTING RECORDS:")

conflicts = df[df["renewal_data_conflict"] == True]

print(
    conflicts[
        [
            "contract_id",
            "vendor_name",
            "auto_renew_metadata",
            "auto_renew_verified"
        ]
    ].to_string(index=False)
)

# 6. Verify ECM-044 specifically
print("\nECM-044 VERIFICATION:")

print(
    df.loc[
        df["contract_id"] == "ECM-044",
        [
            "contract_id",
            "vendor_name",
            "auto_renew_metadata",
            "auto_renew_verified"
        ]
    ].to_string(index=False)
)
