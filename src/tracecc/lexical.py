"""Lightweight normalization and optional language lemmatization."""

from functools import lru_cache

from tracecc.text import normalize_for_match


def simple_lemma(token: str) -> str:
    """Return a stable, lightweight lemma surrogate for all-word indexing."""
    return normalize_for_match(token).strip()


@lru_cache(maxsize=1)
def slovene_lemmatizer() -> object:
    """Load the Slovene lemmatizer lazily."""
    from lemmagen3 import Lemmatizer

    return Lemmatizer("sl")


def slovene_lemma(token: str) -> str:
    """Return a Slovene lemma for an alphabetic token."""
    normalized = token.casefold()
    if not normalized.isalpha():
        return ""
    lemmatizer = slovene_lemmatizer()
    return str(lemmatizer.lemmatize(normalized)).strip()
