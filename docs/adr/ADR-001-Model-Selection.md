# ADR-001: Model Selection – Undercomplete Feedforward Autoencoder

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Dense (Multilayer Perceptron) autoencoder.
- **Rationale:** Unsupervised problem (no labeled "hacked" vs. "normal" data readily available). The bottleneck forces
  the network to learn the structure of *normal* behavior only.
- **Rejected Alternatives:** Isolation Forest / Elliptic Envelope (less capable of capturing non-linear interactions).
  VAE (latent space is fragmented; reconstruction error on a standard autoencoder is simpler to
  calibrate for strict business thresholds).
