"""Domain-agnostic image retrieval: lossless metadata, OCR, colour, a small
image-text embedding model, and per-collection vocabulary learned from the
collection itself. No LLMs and no hardcoded label lists.

Pipeline
  1. extract.py  per file: checksum, every metadata field, file/path tokens,
                 date candidates, colours, perceptual hash, OCR words.
  2. embed.py    one small open-vocabulary image-text model (CPU friendly).
  3. learn.py    per collection: mine vocabulary, ground it visually,
                 propagate tags over a k-NN graph, cluster, tune channel weights.
  4. query.py    rule-based query parsing (dates, events, colours, identifiers,
                 learned vocabulary) + keyword, identifier, vector and tag
                 channels fused with weighted reciprocal-rank fusion.

Nothing extracted is ever discarded: raw values are stored verbatim next to
any derived/normalised form (see store.py).
"""
