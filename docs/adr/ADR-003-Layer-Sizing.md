# ADR-003: Layer Sizing & Hierarchy – 32 -> 16 -> 6 (Symmetric)

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Symmetric layer sizing: Input (11) -> 32 (ReLU, BatchNorm, Dropout 0.15) -> 16 (ReLU) -> Latent (6, ReLU) -> 16
  (ReLU) -> 32 (ReLU) -> Output (11, Linear).
- **Rationale:** 32 neurons offers a 3x expansion ratio on 11 inputs to form non-linear feature combinations without
  unnecessary capacity. 32 is a power of 2 for GPU alignment.
- **Trade-off:** Smaller layers train faster with less memory and lower risk of spurious correlations.
