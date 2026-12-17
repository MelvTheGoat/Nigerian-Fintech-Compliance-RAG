"""Regulator crawlers. Add a regulator by adding a module and registering it here."""

from __future__ import annotations

from src.sources.base import DOC_TYPE_WEIGHT, DiscoveredDocument, Source
from src.sources.cbn import CBNSource
from src.sources.ndpc import NDPCSource

SOURCES: dict[str, type] = {"cbn": CBNSource, "ndpc": NDPCSource}


def get_sources(names: list[str]) -> list[Source]:
    """Instantiate the named sources, ignoring unknown names.

    Args:
        names: Source names, e.g. ``["cbn", "ndpc"]``.

    Returns:
        Source instances in the order given.
    """
    return [SOURCES[name]() for name in names if name in SOURCES]


__all__ = [
    "DOC_TYPE_WEIGHT",
    "SOURCES",
    "CBNSource",
    "DiscoveredDocument",
    "NDPCSource",
    "Source",
    "get_sources",
]
