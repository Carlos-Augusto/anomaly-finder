# Style guide

Applies to all prose in this repository, including the README, docs, code comments, docstrings, and notebooks.

## Voice

- Write the way a thoughtful engineer talks, not like a press release or a LinkedIn post. Be friendly but professional.
- Pick the everyday word. If you would not say it out loud to a coworker, replace it.
- Use exact technical terms where they matter, and explain ones the reader may not know. Avoid business jargon.
- Define project acronyms in `docs/glossary.md`, not in each document. Link to the glossary from the README and from each document that uses them. Articles in `docs/articles/` also define acronyms on first use. Do not invent definitions. Ask human to confirm. Common acronyms (API, CLI, REST, JSON, GPU, UTC, UTF-8, LF, UI, ID, MB, OK, AM, PM) are exempt.
- Keep standard machine learning terms (e.g., MSE). Add the meaning if it helps, but do not replace the term, because a substitute can change the meaning.
- Use one spelling per term: "preprocessing", "autoencoder", "ONNX Runtime", "cyclic", "user session anomaly detection". Titles and diagrams may capitalize.
- Replace adjective stacking and grand claims with what was done and what happened.
- When replacing an inflated verb, keep everything it covered. "Architected" usually means *designed and built*.
- Never open with phrases like "In today's fast-paced world" or "In an ever-evolving landscape".
- Write impersonally: avoid I, we, and you. Commands are fine.

## Formatting

- Use short paragraphs, about 60 words at most.
- Avoid em dashes.
- Avoid titles that join a title and subtitle with a colon. ADR identifiers ("ADR-001: ...") are exempt.
- Do not end headings with a colon.
- Use a hyphen for ranges (`0-23`), not an en dash. En dashes are allowed only in existing ADR headings.
- Give every ADR a Status.
- Use LF line endings, no trailing spaces, and at most one blank line between sections.
- End files with a newline.

## Output hygiene

- Use UTF-8 without zero-width characters, variation selectors, or other invisible Unicode. Check for invisible characters with `python scripts/sanitize_encodings.py --check`.
- Never leave AI markers, meta-commentary, thought blocks, prompt leakage, or placeholders (e.g., `TODO`, `[Insert Metric]`).

## Accuracy

- Check feature counts, value ranges, and ADR references against the code and ADRs.
- Example API responses and model outputs are illustrative. Their values do not need to match the current model.
- Do not state performance or compliance claims without evidence in the repository.
- Edit accepted ADRs only for wording or factual errors. Record a changed decision in a new ADR.
