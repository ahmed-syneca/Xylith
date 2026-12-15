"""Small, explicit finance ontology used by ingestion and context assembly."""

ONTOLOGY = {
    "Document": "An uploaded financial PDF and its provenance.",
    "Page": "A numbered page belonging to a source document.",
    "Chunk": "A short passage extracted from a page for semantic retrieval.",
    "Organization": "A company, customer, supplier, or other named organization.",
    "Account": "A named financial account or account identifier.",
    "Metric": "A finance concept such as revenue, expense, balance, or cash flow.",
    "Policy": "A rule or stated condition that governs a financial process.",
}

RELATIONSHIPS = {
    "HAS_PAGE": "Document contains a page.",
    "HAS_CHUNK": "Page contains an extracted passage.",
    "MENTIONS": "A passage mentions an entity or finance concept.",
    "DEFINED_IN": "A business concept is defined by source text.",
}

FINANCE_TERMS = {
    "revenue": "Metric", "income": "Metric", "expense": "Metric",
    "profit": "Metric", "loss": "Metric", "balance": "Metric",
    "cash flow": "Metric", "accounts receivable": "Account",
    "accounts payable": "Account", "invoice": "Account", "debt": "Metric",
    "interest": "Metric", "policy": "Policy", "risk": "Metric",
    "asset": "Account", "liability": "Account",
}


def extract_concepts(text: str) -> list[tuple[str, str]]:
    import re

    found = {term: label for term, label in FINANCE_TERMS.items() if term in text.lower()}
    # Candidate extractor only: ambiguous named entities should be reviewed in real deployments.
    pattern = r"\b[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,3}\s+(?:Inc\.?|Ltd\.?|LLC|PLC|Corp\.?|Company)\b"
    for match in re.finditer(pattern, text):
        found[match.group(0).strip()] = "Organization"
    return list(found.items())
