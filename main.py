import pandas as pd
import numpy as np
import re

from datetime import datetime

# Load contract dataset
df = pd.read_csv(
    r"C:\Users\Home\Desktop\Brewery_contract\Data\ecommerce_computer_accessories_contracts_108_rows.csv"
)

# Display first 5 records
print(df.head())

# Understand the dataset

# Dataset dimensions
print("Shape:", df.shape)

# Column names
print("\nColumns:")
print(df.columns.tolist())

# Dataset information
df.info()

# Statistical summary
print(df.describe(include="all"))

# Missing values
print(df.isnull().sum())

##Clean column names

# Convert column names to lowercase
df.columns = df.columns.str.lower()

# Replace spaces and special characters with underscores
df.columns = (
    df.columns
    .str.strip()
    .str.replace(r'[^a-z0-9]+', '_', regex=True)
    .str.strip('_')
)

print(df.columns.tolist())

## Remove duplicate records

# Check duplicates
print("Duplicate records:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

## Handle missing values

# Check missing values
missing_values = df.isnull().sum()

print(missing_values[missing_values > 0])

# Fill missing text fields
for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].fillna("")

# Fill missing numerical fields with median
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())
    
## Clean the data
def clean_text(text):

    text = str(text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove unwanted characters
    text = re.sub(r'[^\w\s.,;:/()%&$-]', '', text)

    return text.strip()


# Apply text cleaning
for col in df.select_dtypes(include=["object", "str"]).columns:

    df[col] = df[col].apply(clean_text)

## Convert date columns to datetime format
date_keywords = [
    'date',
    'expiry',
    'expiration',
    'renewal',
    'start',
    'end',
    'deadline'
]

date_columns = [
    'effective_date',
    'expiration_date',
    'renewal_deadline'
]

for col in date_columns:

    df[col] = pd.to_datetime(
        df[col],
        errors='coerce'
    )

for col in date_columns:
    print(f"\n{col}")
    print(df[col].head())
    print("Missing dates:", df[col].isna().sum())
    
## Save the cleaned dataset

df.to_csv(
    "preprocessed_contracts.csv",
    index=False
)

print("Contract preprocessing completed!")
