# ADR-005: Feature Preprocessing Architecture – Cyclic Encoding & Log Transform

Acronyms are defined in the [glossary](../glossary.md).

- **Status:** Accepted
- **Choice:** Convert `Hour` (`0 <= hour < 24`) and `Day` (0-6) into Sine/Cosine pairs. Apply `log(1+x)` to Geolocation Distance.
- **Rationale:** Preserves cyclic continuity for temporal signals (hour 23 is adjacent to 0) and compresses heavy-tail
  distance distributions, preventing extreme distances from dominating loss.
- **Trade-off:** Expands feature set from 9 raw to 11 engineered features.
