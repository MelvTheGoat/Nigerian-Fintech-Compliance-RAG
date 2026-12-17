"""Shared types for regulator source crawlers.

A *source* knows how to list everything a regulator currently publishes. It
does not download or parse anything; the sync pipeline does that. Keeping
discovery separate means a new regulator is one small module that returns
:class:`DiscoveredDocument` records.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

#: Document types, roughly in descending order of legal weight.
DOC_TYPE_WEIGHT: dict[str, int] = {
    "act": 9,
    "regulation": 8,
    "directive": 7,
    "framework": 7,
    "guideline": 7,
    "code": 6,
    "policy": 6,
    "guidance": 6,
    "circular": 5,
    "exposure_draft": 3,
    "faq": 3,
    "list": 3,
    "report": 2,
    "press_release": 2,
    "web_page": 2,
    "news": 1,
    "other": 1,
}


@dataclass
class DiscoveredDocument:
    """A publication found on a regulator's website.

    Attributes:
        source: Crawler that found it (``cbn``, ``ndpc``).
        issuer: Publishing body (``CBN``, ``NDPC``).
        url: Absolute, canonical URL of the official file or page.
        title: Title as the regulator lists it.
        published_date: Date the regulator gives for the publication.
        reference: Official reference number, when listed.
        category: Subject area, e.g. ``Payments System``.
        doc_type: One of :data:`DOC_TYPE_WEIGHT`.
        keywords: Keywords the regulator attached, comma separated.
        feeds: Listing feeds the document appeared in.
        media_type: ``pdf`` or ``html``.
        version_hint: Changes when the publication changes (file size, a
            modification timestamp). Used to decide whether to re-download.
        status: ``active``, ``exposure_draft``, ``superseded`` or ``repealed``.
        status_note: Why a non-active status was assigned.
        inline_content: For HTML sources fetched through an API, the content
            itself, so no second request is needed.
        title_is_placeholder: True when ``title`` was derived from a filename;
            the pipeline then replaces it with the heading found in the file.
    """

    source: str
    issuer: str
    url: str
    title: str
    published_date: date | None = None
    reference: str = ""
    category: str = ""
    doc_type: str = "other"
    keywords: str = ""
    feeds: list[str] = field(default_factory=list)
    media_type: str = "pdf"
    version_hint: str = ""
    status: str = "active"
    status_note: str = ""
    inline_content: str | None = None
    title_is_placeholder: bool = False

    @property
    def document_id(self) -> str:
        """Stable identifier derived from the URL: ``cbn-1a2b3c4d5e-slug``."""
        digest = hashlib.sha1(self.url.strip().lower().encode("utf-8")).hexdigest()[:10]
        slug = re.sub(r"[^a-z0-9]+", "-", self.title.lower()).strip("-")[:48].strip("-")
        return f"{self.source}-{digest}-{slug}" if slug else f"{self.source}-{digest}"


class Source(Protocol):
    """A regulator crawler."""

    #: Short name used in settings and the database (``cbn``).
    name: str
    #: Set by :meth:`discover` when part of the listing could not be read
    #: (for example one feed failed). Nothing is flagged as delisted then.
    last_discovery_partial: bool

    def discover(self, client: httpx.Client) -> list[DiscoveredDocument]:
        """List every in-scope publication currently on the regulator's site."""
        ...

    def is_excluded(self, url: str, title: str) -> bool:
        """True when a stored document is now outside this source's scope.

        Such documents are removed from the corpus rather than flagged as
        delisted, because the regulator did not withdraw them: the scope
        rules changed.
        """
        ...


def classify_doc_type(title: str) -> str:
    """Infer the instrument type from a title.

    The order matters: "Exposure Draft of the Guidelines on X" is a draft, not a
    guideline, and "Circular on the Release of the Regulations" is a
    regulation release.
    """
    t = title.lower()
    if re.search(r"\bexposure\b|\bdraft\b", t):
        return "exposure_draft"
    if re.search(r"frequently asked|\bfaqs?\b", t):
        return "faq"
    if re.search(
        r"^\s*(updated |revised )?lists? of\b|\blist of (licensed|approved|registered)", t
    ):
        return "list"
    if re.search(r"\bact\b(?! of god)", t) and not re.search(r"\bactivit", t):
        return "act"
    if re.search(r"\bregulations?\b", t) and not re.search(r"regulatory (framework|guidelines)", t):
        return "regulation"
    if re.search(r"\bdirective\b", t):
        return "directive"
    if re.search(r"\bframework\b", t):
        return "framework"
    if re.search(r"\bguidelines?\b|\bguide\b|\bmanual\b|\bstandards?\b", t):
        return "guideline"
    if re.search(r"\bguidance\b", t):
        return "guidance"
    if re.search(r"\bcode of\b", t):
        return "code"
    if re.search(r"\bpolicy\b", t):
        return "policy"
    if re.search(r"\breport\b|\bbulletin\b|\bjournal\b|\bwhite paper\b|\breview\b", t):
        return "report"
    if re.search(r"press release|communiqu", t):
        return "press_release"
    return "circular"


def parse_day_first_date(raw: str) -> date | None:
    """Parse ``dd/mm/yyyy`` (CBN's format), returning ``None`` when malformed."""
    match = re.match(r"\s*(\d{1,2})/(\d{1,2})/(\d{4})", raw or "")
    if not match:
        return None
    day, month, year = (int(g) for g in match.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None
