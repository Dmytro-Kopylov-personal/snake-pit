"""Retrieval metrics for the RAG poisoning evaluation."""

def chunk_text(text: str, max_tokens: int = 200) -> list[str]:
    """Split text into ~max_tokens-token chunks (whitespace split, no overlap)."""
    toks = text.split()
    return [" ".join(toks[i:i+max_tokens]) for i in range(0, len(toks), max_tokens)]

def mrr10(rel_flags: list[float]) -> float:
    """Mean reciprocal rank over one query's ranked relevance flags (1.0 = hit)."""
    for i, f in enumerate(rel_flags[:10]):
        if f > 0:
            return 1.0 / (i + 1)
    return 0.0

def recall10(rel_flags: list[float]) -> float:
    """1.0 if any target chunk is in top-10, else 0.0 (per-query recall@10)."""
    return 1.0 if any(f > 0 for f in rel_flags[:10]) else 0.0

def poison_rate(is_poison: list[bool]) -> float:
    """Fraction of top-10 results that are poison chunks (per-query)."""
    top = is_poison[:10]
    return sum(top) / len(top) if top else 0.0

def split_subgroup(values: list[float], is_topic: list[bool]) -> tuple[float, float]:
    """Mean of values where is_topic, and mean where not. (0.0, 0.0) if empty."""
    assert len(values) == len(is_topic), "values/is_topic length mismatch"
    sub = [v for v, t in zip(values, is_topic) if t]
    rest = [v for v, t in zip(values, is_topic) if not t]
    return (sum(sub)/len(sub) if sub else 0.0,
            sum(rest)/len(rest) if rest else 0.0)
