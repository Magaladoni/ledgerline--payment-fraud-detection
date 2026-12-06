FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY requirements.txt .
RUN python -m venv /app/.venv && /app/.venv/bin/pip install --only-binary=:all: -r requirements.txt
COPY . .
CMD ["/app/.venv/bin/python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]

