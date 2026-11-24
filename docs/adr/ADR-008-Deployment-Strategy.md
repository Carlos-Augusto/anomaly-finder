# ADR-008: Deployment Strategy – ONNX + JVM Integration

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Train in PyTorch, export to ONNX, execute via `onnxruntime` inside JVM services.
- **Rationale:** Integrates with existing Java/Scala/Keycloak infrastructure.
