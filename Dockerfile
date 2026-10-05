FROM python:3.12-slim

WORKDIR /app

# Install runtime and healthcheck dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy application code, models, and scripts
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY models/ ./models/

ENV PYTHONPATH=/app/src:/app
EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=3s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "anomaly_finder.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
