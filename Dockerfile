FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# git: GitPython (app/extractors/code.py) shells out to it
# libatomic1: needed by the Node binary bundled with Playwright
RUN apt-get update && apt-get install -y --no-install-recommends git libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (for sentence-transformers): the default Linux wheel pulls
# several GB of NVIDIA libraries that a CPU Space cannot use
RUN pip install --default-timeout=120 --retries 10 torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --default-timeout=120 --retries 10 -r requirements.txt

# Hugging Face runs Docker Spaces as user 1000, so browsers and model caches must
# live outside /root, and data/ must be writable by that user
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright \
    HF_HOME=/opt/hf-cache
RUN useradd -m -u 1000 user

# Chromium + its OS-level deps for the Playwright prototype validator
RUN playwright install --with-deps chromium

# Pre-bake the embedding model so the first user request doesn't stall
# on a cold Hugging Face Hub download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && chown -R user /opt/hf-cache

ENV PYTHONPATH=/app

COPY . .
RUN mkdir -p data/uploads data/chroma_db data/screenshots && chown -R user data
USER user

# Hugging Face Spaces (Docker SDK) expects the app on port 7860
EXPOSE 7860
CMD ["streamlit", "run", "app/ui/streamlit_chat.py", \
     "--server.port=7860", "--server.address=0.0.0.0"]
