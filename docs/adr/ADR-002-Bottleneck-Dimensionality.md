# ADR-002: Bottleneck Dimensionality – 6 Neurons

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Latent space compressed to exactly 6 neurons.
- **Rationale:** The bottleneck is half the input dimension, $N / 2$ $(11 / 2 = 5.5)$, rounded up to 6. 6 neurons provide enough
  capacity to capture core behavior patterns without providing the network enough memory to memorize individual
  users.
- **Trade-off:** 4 neurons caused underfitting; 8 neurons resulted in memorization / overfitting.
