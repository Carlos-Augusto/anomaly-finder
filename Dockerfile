FROM python:3.12-slim

WORKDIR /app

# Install runtime and healthcheck dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy application code, models, and export scripts
COPY src/ ./src/
COPY admin/ ./admin/
COPY models/ ./models/
COPY export_onnx.py .
COPY main.py .

ENV PYTHONPATH=/app
EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=3s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "admin.api:app", "--host", "0.0.0.0", "--port", "8000"]
