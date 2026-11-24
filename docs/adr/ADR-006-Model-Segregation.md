# ADR-006: Handling Categorical/Binary Features – Model Segregation for `is_privileged`

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Model segregation: route users to Model A (Standard) or Model B (Privileged) rather than passing
  `is_privileged` as a feature.
- **Rationale:** Privileged admins behave very differently from standard users. Segregating models reduces false
  positives from population-mixing and prevents the model from memorizing the binary flag.
- **Trade-off:** Requires maintaining two distinct models and scalers.
