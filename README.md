# RAG-Powered Complaint Analysis Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that transforms raw CFPB consumer complaint data into actionable insights for CrediTrust Financial's internal teams.

## Business Problem

CrediTrust Financial receives thousands of customer complaints monthly. Product managers, compliance teams, and support staff spend hours manually reading through complaints to identify trends. This tool reduces that from days to minutes.

## Project Structure
rag-complaint-chatbot/

├── notebooks/eda_preprocessing.py   # Task 1: EDA and preprocessing

├── src/chunk_and_embed.py           # Task 2: Chunking and embedding

├── src/rag_pipeline.py              # Task 3: RAG pipeline

├── app.py                           # Task 4: Gradio UI

├── data/processed/                  # Plots and outputs (gitignored for large files)

├── vector_store/                    # FAISS index (gitignored)

└── tests/test_pipeline.py           # Unit tests

## Setup

```bash
git clone https://github.com/mycodebook123/rag-complaint-chatbot.git
cd rag-complaint-chatbot
pip install -r requirements.txt
```

Create a `.env` file:
GROQ_API_KEY=your_groq_api_key

Download the CFPB dataset and place in `data/raw/complaints.csv`.

## Running the Pipeline

```bash
# Task 1: EDA and preprocessing
python notebooks/eda_preprocessing.py

# Task 2: Chunking and embedding
python src/chunk_and_embed.py

# Task 3: RAG evaluation
python src/rag_pipeline.py

# Task 4: Launch UI
python app.py
```

## Key Findings

- Dataset: 9.6M rows, 456,783 filtered complaints across 4 product categories
- Credit Card: 189,334 complaints (largest category)
- Average narrative length: 199 words
- 34,639 chunks from 12,000 sampled complaints
- Embedding model: all-MiniLM-L6-v2 (384 dimensions)
- LLM: Llama 3.1 8B via Groq API

## Tech Stack

- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Vector Store: FAISS
- LLM: Llama 3.1 8B (Groq)
- UI: Gradio
- Data: CFPB Consumer Complaint Database