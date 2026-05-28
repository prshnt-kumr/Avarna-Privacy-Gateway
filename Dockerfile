FROM python:3.11-slim

WORKDIR /app

# Install system deps needed by spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy English model (lg for best accuracy, sm for smaller footprint)
RUN python -m spacy download en_core_web_lg || \
    python -m spacy download en_core_web_sm || \
    echo "WARNING: No spaCy model downloaded — will use regex fallback"

# Pre-download default sentence-transformers model for local embeddings
# BAAI/bge-large-en-v1.5 (~335MB) — best retrieval quality for complex multi-doc queries
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5', trust_remote_code=True)" || \
    echo "WARNING: Could not pre-download embedding model — will download on first use"

COPY . .

EXPOSE 7860

CMD ["python", "main.py"]
