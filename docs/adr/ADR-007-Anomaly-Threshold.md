# ADR-007: Anomaly Threshold – Statistical Percentile (99th) + Feature Attribution

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Dynamic threshold at 99th percentile of reconstruction errors on validation set, combined with per-feature
  reconstruction error attribution.
- **Rationale:** Follows the variance of each population and provides explainable attribution per feature.
  The threshold is recalculated each time a model is trained and stays fixed until the next training run.
