# ADR-000: Python Stack & Architecture

## Status

Accepted

## Context & Problem Statement

The anomaly detection engine must provide full auditability, support custom
loss/threshold definitions, offer high numerical stability, and easily export to standard Open Neural Network Exchange (ONNX) format for deployment
within Identity and Access Management (IAM) services based on the Java Virtual Machine (JVM).

## Decision

- **Deep Learning Framework:** Pure PyTorch (`torch.nn`) with explicit manual training loops. Avoid high-level
  abstractions like PyTorch Lightning to ensure fine-grained tensor control and auditability.
- **Data Preprocessing & Scaling:** Pandas for tabular manipulation, NumPy for vector operations, Scikit-learn
  (`StandardScaler`) for feature normalization.
- **Inference & Microservices:** FastAPI with Uvicorn for local/admin REST API, ONNX Runtime (`onnxruntime`) for
  efficient model inference and interoperability with the JVM ecosystem.
- **Testing & Verification:** Pytest for unit and integration testing.
- **Environment Management:** Local isolated virtual environment (`.venv`) with pinned `requirements.txt`.

## Consequences

- **Positive:** Full auditability, direct tensor access for per-feature attribution, clean export to ONNX.
- **Negative:** Minor boilerplate for manual training loop, which is mitigated through modular project structure in
  `src/`.
