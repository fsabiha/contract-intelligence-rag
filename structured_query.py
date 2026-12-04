
import pandas as pd

# --------------------------------------------------
# 1. Load reconciled contract data
# --------------------------------------------------

df = pd.read_csv("reconciled_contracts.csv")

# --------------------------------------------------
# 2. Data cleaning and standardization
# --------------------------------------------------

# Convert date columns
date_columns = [
    "effective_date",
    "expiration_date",
    "renewal_deadline"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# Convert notice period to numeric
df["notice_period_days"] = pd.to_numeric(
    df["notice_period_days"],
    errors="coerce"
)

# Normalize verified auto-renewal values
df["auto_renew_verified"] = (
    df["auto_renew_verified"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# --------------------------------------------------
# 3. Query 1: Contracts with automatic renewal
# --------------------------------------------------

print("\n" + "=" * 70)
print("CONTRACTS WITH AUTOMATIC RENEWAL")
print("=" * 70)

auto_renew_contracts = df[
    df["auto_renew_verified"].isin(["yes", "true", "1"])
]

print("Total contracts:", len(auto_renew_contracts))

print(
    auto_renew_contracts[
        [
            "contract_id",
            "vendor_name",
            "expiration_date",
            "renewal_deadline",
            "auto_renew_verified"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 4. Query 2: Contracts requiring exactly 90 days'
#    advance notice
# --------------------------------------------------

print("\n" + "=" * 70)
print("CONTRACTS REQUIRING 90 DAYS ADVANCE NOTICE")
print("=" * 70)

notice_90_contracts = df[
    df["notice_period_days"] == 90
]

print("Total contracts:", len(notice_90_contracts))

print(
    notice_90_contracts[
        [
            "contract_id",
            "vendor_name",
            "notice_period_days",
            "expiration_date",
            "renewal_deadline"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 5. Query 3: Contracts expiring in 2027
# --------------------------------------------------

print("\n" + "=" * 70)
print("CONTRACTS EXPIRING IN 2027")
print("=" * 70)

contracts_expiring_2027 = df[
    df["expiration_date"].dt.year == 2027
]

print("Total contracts:", len(contracts_expiring_2027))

print(
    contracts_expiring_2027[
        [
            "contract_id",
            "vendor_name",
            "expiration_date",
            "notice_period_days",
            "auto_renew_verified"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("STRUCTURED QUERY SUMMARY")
print("=" * 70)

print("Total records:", len(df))
print("Automatic renewal contracts:", len(auto_renew_contracts))
print("Contracts with 90-day notice:", len(notice_90_contracts))
print("Contracts expiring in 2027:", len(contracts_expiring_2027))
