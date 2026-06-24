# src/rag_pipeline.py
# Task 3: RAG Core Logic — Retriever + Generator (Groq LLM)

import os
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── 1. Load vector store ──────────────────────────────────────────────────────
print("Loading FAISS index and metadata...")
index = faiss.read_index("vector_store/sample_faiss.index")
chunks_df = pd.read_pickle("vector_store/sample_chunks_metadata.pkl")
print(f"Index loaded: {index.ntotal:,} vectors")

# ── 2. Load embedding model ───────────────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ── 3. Groq client ────────────────────────────────────────────────────────────
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
print("Groq client ready.\n")

# ── 4. Prompt template ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a financial analyst assistant for CrediTrust Financial.
Your task is to answer questions about customer complaints.
Use ONLY the retrieved complaint excerpts provided by the user.
Be concise, specific, and evidence-based.
If the context doesn't contain enough information, say so clearly."""

# ── 5. Retriever ──────────────────────────────────────────────────────────────
def retrieve(question, k=5):
    q_emb = embedder.encode([question], convert_to_numpy=True).astype(np.float32)
    distances, indices = index.search(q_emb, k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        row = chunks_df.iloc[idx]
        results.append({
            "text": row["text"],
            "product_category": row["product_category"],
            "complaint_id": row["complaint_id"],
            "issue": row["issue"],
            "distance": float(dist),
        })
    return results

# ── 6. Generator ──────────────────────────────────────────────────────────────
def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        f"[{i+1}] (Product: {c['product_category']} | Issue: {c['issue']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=300,
        temperature=0.2,
    )
    return response.choices[0].message.content

# ── 7. Full RAG pipeline ──────────────────────────────────────────────────────
def ask(question, k=5):
    chunks = retrieve(question, k=k)
    answer = generate_answer(question, chunks)
    return answer, chunks

# ── 8. Evaluation ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    TEST_QUESTIONS = [
        "Why are customers unhappy with credit cards?",
        "What are the most common issues with money transfers?",
        "What problems do customers report about savings accounts?",
        "Are there complaints about fraud or unauthorized charges?",
        "What do customers say about loan repayment problems?",
    ]

    print("=" * 70)
    print("RAG EVALUATION")
    print("=" * 70)

    for q in TEST_QUESTIONS:
        print(f"\nQ: {q}")
        answer, chunks = ask(q)
        print(f"A: {answer}")
        print("Sources:")
        for i, c in enumerate(chunks[:2]):
            print(f"  [{i+1}] {c['product_category']} | {c['issue']}")
            print(f"       \"{c['text'][:100]}...\"")
        print("-" * 70)

    print("\nTask 3 complete!")