# notebooks/eda_preprocessing.py
# Task 1: EDA and Preprocessing for CFPB Complaint Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os

os.makedirs("data/processed", exist_ok=True)

TARGET_PRODUCTS = {
    "Credit card": "Credit Card",
    "Credit Card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Personal loan": "Personal Loan",
    "Consumer Loan": "Personal Loan",
    "Payday loan, title loan, or personal loan": "Personal Loan",
    "Payday loan": "Personal Loan",
    "Savings account": "Savings Account",
    "Checking or savings account": "Savings Account",
    "Money transfer": "Money Transfer",
    "Money transfer, virtual currency, or money service": "Money Transfer",
    "Money transfers": "Money Transfer",
}

BOILERPLATE = [
    r"i am writing to file a complaint",
    r"i am writing to complain",
    r"to whom it may concern",
    r"xxxx",
    r"xx/xx/xxxx",
]

def clean_text(text):
    text = str(text).lower()
    for pattern in BOILERPLATE:
        text = re.sub(pattern, "", text)
    text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

COLS = [
    "Complaint ID", "Product", "Issue", "Sub-issue",
    "Consumer complaint narrative", "Company", "State", "Date received",
]

print("Reading CSV in chunks...")
chunks = []
product_counts = {}
total_rows = 0
with_narrative = 0
without_narrative = 0

for i, chunk in enumerate(pd.read_csv(
    "data/raw/complaints.csv",
    usecols=COLS,
    low_memory=False,
    chunksize=50000,
    on_bad_lines="skip",
)):
    total_rows += len(chunk)

    # narrative counts
    with_narrative += chunk["Consumer complaint narrative"].notna().sum()
    without_narrative += chunk["Consumer complaint narrative"].isna().sum()

    # product counts
    for prod, count in chunk["Product"].value_counts().items():
        product_counts[prod] = product_counts.get(prod, 0) + count

    # filter
    chunk["product_category"] = chunk["Product"].map(TARGET_PRODUCTS)
    chunk = chunk[chunk["product_category"].notna()]
    chunk = chunk[chunk["Consumer complaint narrative"].notna()]

    if len(chunk) > 0:
        chunk["cleaned_narrative"] = chunk["Consumer complaint narrative"].apply(clean_text)
        chunk["word_count"] = chunk["cleaned_narrative"].str.split().str.len()
        chunks.append(chunk)

    if (i + 1) % 10 == 0:
        print(f"  Processed {total_rows:,} rows so far...")

print(f"\nTotal rows in dataset: {total_rows:,}")
print(f"With narrative: {with_narrative:,}")
print(f"Without narrative: {without_narrative:,}")

print("\nTop products:")
for k, v in sorted(product_counts.items(), key=lambda x: -x[1])[:15]:
    print(f"  {k}: {v:,}")

# Combine filtered chunks
df = pd.concat(chunks, ignore_index=True)
print(f"\nFiltered dataset: {len(df):,} rows")
print("\nProduct category breakdown:")
print(df["product_category"].value_counts())

# Word count stats
print(f"\nNarrative word count stats:")
print(df["word_count"].describe())

# Plot 1: product distribution
plt.figure(figsize=(8, 5))
df["product_category"].value_counts().plot(kind="bar")
plt.title("Complaints by Product Category")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("data/processed/product_distribution.png")
plt.close()

# Plot 2: word count distribution
plt.figure(figsize=(10, 5))
df["word_count"].clip(upper=1000).plot(kind="hist", bins=50)
plt.title("Narrative Word Count Distribution (capped at 1000)")
plt.xlabel("Word Count")
plt.tight_layout()
plt.savefig("data/processed/narrative_length_distribution.png")
plt.close()

print("Saved plots to data/processed/")

# Save output
df = df.rename(columns={
    "Complaint ID": "complaint_id",
    "Product": "product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Company": "company",
    "State": "state",
    "Date received": "date_received",
    "Consumer complaint narrative": "original_narrative",
})

output_cols = [
    "complaint_id", "product_category", "product",
    "issue", "sub_issue", "company", "state",
    "date_received", "original_narrative", "cleaned_narrative", "word_count"
]

df[output_cols].to_csv("data/processed/filtered_complaints.csv", index=False)
print(f"\nSaved filtered_complaints.csv — {len(df):,} rows")
print("\nTask 1 complete!")