# ADR-000: Python Stack & Architecture

Acronyms are defined in the [glossary](../glossary.md).

## Status

Accepted. [ADR-011](ADR-011-Project-Scope.md) changes the deployment context.

## Context & Problem Statement

The anomaly detection engine must provide full auditability, support custom
loss/threshold definitions, offer high numerical stability, and easily export to standard ONNX format for deployment
within IAM services based on the JVM.

## Decision

- **Deep Learning Framework:** Pure PyTorch (`torch.nn`) with explicit manual training loops. Avoid high-level
  abstractions like PyTorch Lightning to keep fine-grained tensor control and auditability.
- **Data Preprocessing & Scaling:** Pandas for tabular manipulation, NumPy for vector operations, Scikit-learn
  (`StandardScaler`) for feature normalization.
- **Inference & Microservices:** FastAPI with Uvicorn for local/admin REST API, ONNX Runtime (`onnxruntime`) for
  model inference and interoperability with JVM services.
- **Testing & Verification:** Pytest for unit and integration testing.
- **Environment Management:** Local isolated virtual environment (`.venv`) with pinned `requirements.txt`.

## Consequences

- **Positive:** Full auditability, direct tensor access for per-feature attribution, clean export to ONNX.
- **Negative:** Minor boilerplate for manual training loop, which is mitigated through modular project structure in
  `src/`.
