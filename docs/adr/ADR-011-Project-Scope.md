# ADR-011: Project Scope

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Supersedes:** The IAM deployment context in [ADR-000](ADR-000-Python-Stack.md), the Keycloak integration and required
  JVM target in [ADR-008](ADR-008-Deployment-Strategy.md), and the IAM scope in
  [ADR-010](ADR-010-Feature-Definitions.md).
- **Unchanged:** The feature definitions, transformations, and 11-dimensional model input vector in
  [ADR-010](ADR-010-Feature-Definitions.md).
- **Choice:** Detect anomalies in user sessions, whatever system the sessions come from. IAM systems and Keycloak
  are not direct targets. ONNX export stays, and running the models on the JVM is optional.
- **Rationale:** Some model inputs cannot be obtained directly from Keycloak: `data_transfer_mb`, `geo_distance`, and
  `session_duration`.
- **Trade-off:** Callers must collect and combine the session attributes before scoring. The ONNX graph contains only the
  autoencoder, so a JVM caller must also implement feature engineering, scaling, model routing, the threshold check, and
  feature attribution.
- **Possible follow-up:** Evaluate including feature engineering, scaling, scoring, and the threshold check in the ONNX
  graph, or generating Java and Python code from one shared definition. Neither is decided. A choice would be recorded in
  a new ADR.
