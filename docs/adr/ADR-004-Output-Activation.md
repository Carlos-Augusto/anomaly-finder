# ADR-004: Output Activation – Linear (Identity) over Sigmoid

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Linear activation on the final output layer.
- **Rationale:** Sigmoid clips predictions to [0, 1], which artificially compresses reconstruction errors for extreme
  anomalies. Linear activation allows unbounded predictions, so extreme outliers produce large reconstruction
  errors.
- **Rejected Alternatives:** Sigmoid (standard for normalized image data, inappropriate for tabular data with long
  tails).
