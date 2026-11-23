# Style guide

Applies to all prose in this repository, including the README, docs, code comments, docstrings, and notebooks.

## Voice

- Write the way a thoughtful engineer talks, not like a press release or a LinkedIn post. Be friendly but professional.
- Pick the everyday word. If you would not say it out loud to a coworker, replace it.
- Use exact technical terms where they matter, and explain ones the reader may not know. Avoid business jargon.
- Define an acronym on first use in each document. Do not invent it. Ask human to confirm. Common acronyms (API, CLI, REST, JSON, GPU, UTC, UTF-8, LF, UI, ID, MB, OK, AM, PM) are exempt.
- Use one spelling per term: "preprocessing", "autoencoder", "ONNX Runtime", "cyclic".
- Replace adjective stacking and grand claims with what was done and what happened.
- When replacing an inflated verb, keep everything it covered. "Architected" usually means *designed and built*.
- Never open with phrases like "In today's fast-paced world" or "In an ever-evolving landscape".
- Write impersonally: avoid I, we, and you. Commands are fine in instructions. Commands are not an issue.

## Formatting

- Use short paragraphs.
- Avoid em dashes.
- Avoid titles that join a title and subtitle with a colon. ADR identifiers ("ADR-001: ...") are exempt.
- Do not end headings with a colon.
- Use a hyphen for ranges (`0-23`), not an en dash.
- Give every ADR a Status.
- Use LF line endings, no trailing spaces, and at most one blank line between sections.
- End files with a newline.

## Output hygiene

- Use UTF-8 without zero-width characters, variation selectors, or other invisible Unicode. Check for invisible characters with `python scripts/sanitize_encodings.py --check`.
- Never leave AI markers, meta-commentary, thought blocks, prompt leakage, or placeholders (e.g., `TODO`, `[Insert Metric]`).
- Check feature counts, value ranges, and ADR references against the code and ADRs.
