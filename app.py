import os
import pandas as pd
import numpy as np
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

print("Loading FAISS index...")
index = faiss.read_index("vector_store/sample_faiss.index")
chunks_df = pd.read_pickle("vector_store/sample_chunks_metadata.pkl")

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are a financial analyst assistant for CrediTrust Financial.
Answer questions about customer complaints using ONLY the retrieved excerpts provided.
Be concise and evidence-based. If context is insufficient, say so."""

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

def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        f"[{i+1}] (Product: {c['product_category']} | Issue: {c['issue']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        max_tokens=300,
        temperature=0.2,
    )
    return response.choices[0].message.content

def ask(question):
    chunks = retrieve(question)
    answer = generate_answer(question, chunks)
    sources = "\n\n".join(
        f"**[{i+1}] {c['product_category']} — {c['issue']}**\n> {c['text'][:200]}..."
        for i, c in enumerate(chunks[:3])
    )
    return answer, sources

def respond(question, history):
    if not question.strip():
        return history, "", ""
    answer, sources = ask(question)
    history = history + [[question, answer]]
    return history, sources, ""

with gr.Blocks(title="CrediTrust Complaint Analyzer") as demo:
    gr.Markdown("""
    # 🏦 CrediTrust Financial — Complaint Analysis Assistant
    Ask questions about customer complaints across Credit Cards, Personal Loans, Savings Accounts, and Money Transfers.
    """)

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Conversation", height=400)
            question_box = gr.Textbox(
                placeholder="e.g. Why are customers unhappy with credit cards?",
                label="Your Question",
                lines=2,
            )
            with gr.Row():
                submit_btn = gr.Button("Ask", variant="primary")
                clear_btn = gr.Button("Clear")

        with gr.Column(scale=1):
            sources_box = gr.Markdown(
                value="*Sources will appear here after you ask a question.*"
            )

    gr.Markdown("""
    ### Example Questions
    - Why are customers unhappy with credit cards?
    - What are the most common money transfer complaints?
    - Are there reports of fraud in savings accounts?
    - What issues do customers face with loan repayments?
    """)

    history_state = gr.State([])

    submit_btn.click(
        respond,
        inputs=[question_box, history_state],
        outputs=[chatbot, sources_box, question_box],
    ).then(lambda h: h, inputs=[chatbot], outputs=[history_state])

    question_box.submit(
        respond,
        inputs=[question_box, history_state],
        outputs=[chatbot, sources_box, question_box],
    ).then(lambda h: h, inputs=[chatbot], outputs=[history_state])

    clear_btn.click(
        lambda: ([], [], "*Sources will appear here.*"),
        outputs=[chatbot, history_state, sources_box],
    )

if __name__ == "__main__":
    demo.launch(
        share=False,
        allowed_paths=["data/processed/"]
    )