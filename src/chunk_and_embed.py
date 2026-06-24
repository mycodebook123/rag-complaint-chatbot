# src/chunk_and_embed.py
# Task 2: Chunking, Embedding, and Vector Store Indexing

import pandas as pd
import numpy as np
import faiss
import pickle
import os
from sentence_transformers import SentenceTransformer

os.makedirs("vector_store", exist_ok=True)

# ── 1. Load filtered data ─────────────────────────────────────────────────────
print("Loading filtered complaints...")
df = pd.read_csv("data/processed/filtered_complaints.csv")
print(f"Loaded {len(df):,} rows")

# ── 2. Stratified sample of 12,000 ───────────────────────────────────────────
SAMPLE_SIZE = 12000
print(f"\nCreating stratified sample of {SAMPLE_SIZE:,}...")

sampled = df.groupby("product_category", group_keys=False).apply(
    lambda x: x.sample(
        n=min(len(x), int(SAMPLE_SIZE * len(x) / len(df))),
        random_state=42
    )
)
# top up to exactly 12000 if slightly under
if len(sampled) < SAMPLE_SIZE:
    remaining = df[~df.index.isin(sampled.index)]
    top_up = remaining.sample(n=SAMPLE_SIZE - len(sampled), random_state=42)
    sampled = pd.concat([sampled, top_up])

sampled = sampled.reset_index(drop=True)
print("Sample breakdown:")
print(sampled["product_category"].value_counts())

# ── 3. Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE = 500      # characters
CHUNK_OVERLAP = 50

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping character-level chunks."""
    text = str(text).strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

print("\nChunking narratives...")
records = []
for _, row in sampled.iterrows():
    chunks = chunk_text(row["cleaned_narrative"])
    for i, chunk in enumerate(chunks):
        records.append({
            "complaint_id": row["complaint_id"],
            "product_category": row["product_category"],
            "issue": row["issue"],
            "company": row["company"],
            "state": row["state"],
            "chunk_index": i,
            "total_chunks": len(chunks),
            "text": chunk,
        })

chunks_df = pd.DataFrame(records)
print(f"Total chunks: {len(chunks_df):,}")
print(f"Avg chunks per complaint: {len(chunks_df)/len(sampled):.1f}")

# Save chunks
chunks_df.to_csv("data/processed/sample_chunks.csv", index=False)
print("Saved sample_chunks.csv")

# ── 4. Embedding ──────────────────────────────────────────────────────────────
print("\nLoading embedding model (all-MiniLM-L6-v2)...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings... (this takes 5-10 minutes)")
texts = chunks_df["text"].tolist()
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
)
print(f"Embeddings shape: {embeddings.shape}")

# ── 5. Build FAISS index ──────────────────────────────────────────────────────
print("\nBuilding FAISS index...")
dim = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dim)
index.add(embeddings.astype(np.float32))
print(f"FAISS index size: {index.ntotal:,} vectors")

# Save index and metadata
faiss.write_index(index, "vector_store/sample_faiss.index")
chunks_df.to_pickle("vector_store/sample_chunks_metadata.pkl")
np.save("vector_store/sample_embeddings.npy", embeddings)

print("\nSaved to vector_store/:")
print("  sample_faiss.index")
print("  sample_chunks_metadata.pkl")
print("  sample_embeddings.npy")
print("\nTask 2 complete!")