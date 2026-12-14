# Company Documents RAG Q&A

A role-aware question-answering system over company documents. It combines semantic and keyword search, cites retrieved sources, refuses unsupported questions, and writes a trace for each answer.

## Features

- Ingests Markdown, text, PDF, and DOCX files
- Chunks Markdown and DOCX using heading structure
- Combines local semantic embeddings with BM25 using reciprocal rank fusion
- Filters chunks by the user's role before answer generation
- Returns citations containing document and chunk IDs
- Refuses questions unsupported by accessible sources
- Saves a JSON trace for each answer
- Evaluates retrieval quality, answer correctness, citations, latency, and permission leaks

## Requirements

- Python 3.12
- An OpenRouter API key for answer generation
- Internet access for the first download of the local embedding model

## Setup on Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env