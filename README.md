\# Tata Play Subscriber Retention \& Support Copilot



\## Overview

This repository implements an end-to-end data science, machine learning, and retrieval-augmented support system for Tata Play's retention and customer support operations. Across four connected modules, raw subscriber and recharge exports are audited and stored in SQLite (Part A), modeled for April 2026 churn with cost-sensitive threshold tuning (Part B), segmented into behavioral tiers with regularized spend forecasting (Part C), and integrated into a grounded LLM Copilot for ticket triage, policy Q\&A, and retention brief generation (Part D).



\*\*Library versions used:\*\* Python 3.11, `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==5.3.0`, `joblib==1.6.0` (exact versions recorded in `requirements.txt`).  

\*\*Embedding model used:\*\* `SentenceTransformerEmbeddingFunction(model\_name="all-MiniLM-L6-v2")` with ChromaDB cosine distance (`metadata={"hnsw:space": "cosine"}`).



\---



\## Reproduce



1\. \*\*Create and activate a virtual environment, then install dependencies:\*\*

&#x20;  ```bash

&#x20;  python -m venv venv

&#x20;  source venv/bin/activate        # Windows: venv\\Scripts\\activate

&#x20;  pip install -r requirements.txt

