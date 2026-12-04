
import pandas as pd

# Load the preprocessed dataset
df = pd.read_csv("preprocessed_contracts.csv")

# Preserve the original metadata
df["auto_renew_metadata"] = (
    df["auto_renew"].astype(str).str.strip().str.lower()
)

# Initially retain the original metadata
df["auto_renew_verified"] = df["auto_renew_metadata"].copy()

# Seven contracts manually confirmed to have NO automatic renewal
confirmed_no_renewal = [
    "ECM-013",
    "ECM-040",
    "ECM-042",
    "ECM-046",
    "ECM-048",
    "ECM-060",
    "ECM-101"
]

# Apply the seven corrections
df.loc[
    df["contract_id"].isin(confirmed_no_renewal),
    "auto_renew_verified"
] = "no"

# One contract manually confirmed to have automatic renewal
confirmed_yes_renewal = [
    "ECM-044"
]

# Apply the reverse correction
df.loc[
    df["contract_id"].isin(confirmed_yes_renewal),
    "auto_renew_verified"
] = "yes"

# Flag records where original and verified metadata disagree
df["renewal_data_conflict"] = (
    df["auto_renew_metadata"] != df["auto_renew_verified"]
)

# Save reconciled dataset
df.to_csv("reconciled_contracts.csv", index=False)

print("Reconciliation completed!")
print("\nNumber of records:", len(df))

print("\nOriginal metadata counts:")
print(df["auto_renew_metadata"].value_counts())

print("\nVerified metadata counts:")
print(df["auto_renew_verified"].value_counts())

print("\nConfirmed conflicts:")
print(df["renewal_data_conflict"].sum())

print("\nConflict details:")

print(
    df.loc[
        df["renewal_data_conflict"],
        [
            "contract_id",
            "vendor_name",
            "auto_renew_metadata",
            "auto_renew_verified"
        ]
    ].to_string(index=False)
)

print("\nReconciled dataset saved as reconciled_contracts.csv")
