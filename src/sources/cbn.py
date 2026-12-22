"""Central Bank of Nigeria crawler.

cbn.gov.ng renders its document libraries client-side from JSON endpoints
(``/api/GetAllCirculars``, ``/api/GetPSMDGuidelines`` ...). Each returns every
publication in that library with its reference number, date, keywords and a
link to the PDF. Reading those endpoints is both more complete and far more
stable than scraping the HTML.

Scope: everything regulatory. Market-operations noise is filtered out by title:
FX and T-bill auction results, weekly deposit/lending rate tables, holiday
closures, newsletters and event notices. Lists of licensed institutions are
kept, but only the newest edition of each list.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from urllib.parse import quote, urljoin

import httpx

from src.sources.base import (
    DiscoveredDocument,
    classify_doc_type,
    parse_day_first_date,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://www.cbn.gov.ng"

#: Listing endpoint -> subject category. Order matters: when a document is in
#: several feeds, the first matching feed here names its category.
FEEDS: dict[str, str] = {
    "GetPSMDGuidelines": "Payments System",
    "GetPSMDCirculars": "Payments System",
    "GetAMLCFTGuidelines": "AML/CFT/CPF",
    "GetAMLCFT": "AML/CFT/CPF",
    "GetAMLCFTReports": "AML/CFT/CPF",
    "GetComplianceCirculars": "Compliance",
    "GetFPRGuidelines": "Financial Policy & Regulation",
    "GetFPRCircularsNotices": "Financial Policy & Regulation",
    "GetBSDGuidelines": "Banking Supervision",
    "GetBSDCirculars": "Banking Supervision",
    "GetSupervisionCirculars": "Banking Supervision",
    "GetSupervisionPublications": "Banking Supervision",
    "GetTEDCirculars": "Trade & Exchange",
    "GetMoneyCredForTrdExGuidl": "Trade & Exchange",
    "GetDFDGuidelines": "Development Finance",
    "GetDFDCirculars": "Development Finance",
    "GetFinMarketsCirculars": "Financial Markets",
    "GetPolicyANDGuidlnes": "Policy & Guidelines",
    "GetMicrofinanceReports": "Other Financial Institutions",
    "GetCSDCirculars": "Reserve Management",
    "GetReserveMgtCirculars": "Reserve Management",
    "GetAllCirculars": "",
}

#: Reference-number prefix -> category, for documents only in the catch-all feed.
REFERENCE_PREFIX_CATEGORY: dict[str, str] = {
    "BSD": "Banking Supervision",
    "BKS": "Banking Supervision",
    "BKSD": "Banking Supervision",
    "FPR": "Financial Policy & Regulation",
    "FPRD": "Financial Policy & Regulation",
    "TED": "Trade & Exchange",
    "FEM": "Trade & Exchange",
    "BPS": "Payments System",
    "BPSD": "Payments System",
    "PSM": "Payments System",
    "PSMD": "Payments System",
    "PSP": "Payments System",
    "PSS": "Payments System",
    "PSD": "Payments System",
    "BOD": "Banking Operations",
    "OFI": "Other Financial Institutions",
    "OFISD": "Other Financial Institutions",
    "OFID": "Other Financial Institutions",
    "MFNL": "Other Financial Institutions",
    "DFD": "Development Finance",
    "ACGSF": "Development Finance",
    "CACS": "Development Finance",
    "PAIF": "Development Finance",
    "DFA": "Development Finance",
    "FMD": "Financial Markets",
    "NTB": "Financial Markets",
    "NTBS": "Financial Markets",
    "COD": "Currency Operations",
    "CCD": "Corporate Communications",
    "CPD": "Consumer Protection",
    "CMD": "Compliance",
    "FOD": "Reserve Management",
    "MPC": "Monetary Policy",
}

#: Titles matching any of these are market operations or housekeeping, not rules.
_NOISE = re.compile(
    r"""
    \bauction\b
    | \b(w|r)?das\b
    | treasury\s+bills?\s+issue | \bntbs?\b\s+issue | issue\s+programme
    | deposit\s+and\s+lending\s+rates
    | interest\s+rates?\s+(as\s+at|for\s+the\s+week)
    | exchange\s+rates?\s+(as\s+at|for\b)
    | \bclosure\b | early\s+closing | public\s+holiday | \bholiday\b
    | newsletter
    | pilgrim
    | ^\s*terrorist\s*\d
    | delegation | \bseminar\b | \bworkshop\b | sensiti[sz]ation | \bretreat\b
    | performance\s+as\s+at
    | request\s+for\s+(submission\s+of\s+)?proposal | expression\s+of\s+interest
    | \brecruitment\b | \bvacanc | \btender\b | \bprocurement\b
    | baseline\s+survey
    | ^\s*invitation
    """,
    re.IGNORECASE | re.VERBOSE,
)

#: Instruments that are kept even when their title trips the noise filter, e.g.
#: "Guidelines on the Operations of the ... Auction System".
_ALWAYS_KEEP = re.compile(r"guideline|framework|regulation|policy|manual|code of", re.I)

#: Publications still in force in part, and what a later one changed. The listings
#: do not say so, and the old figures read as current. They are identified by date
#: and reference number, because the CBN has used some numbers more than once.
_TIER_LIMITS_REVIEWED = (
    "The deposit, balance and mobile limits for Tier 1 and Tier 2 (Levels 1 and 2) in this "
    "document were replaced by circular FPR/DIR/CIR/GEN/06/002 of July 2016."
)
LATER_CHANGES: dict[tuple[str, str], str] = {
    ("2013-01-23", "FPD/DIR/CIR/GEN/02/001"): _TIER_LIMITS_REVIEWED,
    ("2014-02-28", "FPR/DIR/GEN/CIR/01/004"): _TIER_LIMITS_REVIEWED,
}

#: Feeds that are mostly reports; only rule-making instruments are taken from them.
_INSTRUMENTS_ONLY_FEEDS = {"GetMicrofinanceReports"}

_HREF = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.I)


def canonical_url(link: str) -> str | None:
    """Turn a listing ``link`` into an absolute, percent-encoded PDF URL.

    Listings contain plain paths with spaces (``/Out/2026/CCD/A B.pdf``),
    relative paths (``../out/...``) and, occasionally, a whole ``<a>`` tag.

    Returns:
        The absolute URL, or ``None`` when the link is empty or not a PDF.
    """
    link = (link or "").strip()
    if not link:
        return None
    href = _HREF.search(link)
    if href:
        link = href.group(1)
    if link.startswith("../"):
        link = "/" + link.lstrip("./")
    absolute = urljoin(BASE_URL + "/", link)
    if not absolute.lower().endswith(".pdf"):
        return None
    # Keep existing escapes ("%20") and URL syntax; encode spaces and the rest.
    return quote(absolute, safe=":/%?&=()',+-_.~!$*;@")


def _reference_category(reference: str) -> str:
    prefix = re.split(r"[/\\\s-]", reference.strip().upper(), maxsplit=1)[0]
    return REFERENCE_PREFIX_CATEGORY.get(prefix, "")


def _list_family(title: str) -> str:
    """Normalise a "List of ..." title so editions of the same list compare equal."""
    t = title.lower()
    t = re.sub(r"\bas\s+at\b.*$", "", t)
    t = re.sub(
        r"\b(january|february|march|april|may|june|july|august|september|october|"
        r"november|december)\b",
        " ",
        t,
    )
    t = re.sub(r"\d+(st|nd|rd|th)?", " ", t)
    t = re.sub(r"\b(updated|revised|new|current|latest)\b", " ", t)
    return re.sub(r"[^a-z]+", " ", t).strip()


def _status_for(title: str, doc_type: str) -> tuple[str, str]:
    if doc_type == "exposure_draft":
        return "exposure_draft", "Published for consultation; not in force as written."
    return "active", ""


class CBNSource:
    """Discovers publications from cbn.gov.ng's document-library endpoints."""

    name = "cbn"

    def __init__(self, feeds: dict[str, str] | None = None) -> None:
        """Configure which listing feeds to read.

        Args:
            feeds: Feed name -> category map; defaults to :data:`FEEDS`.
        """
        self.feeds = feeds or FEEDS
        self.last_discovery_partial = False

    def _fetch_feed(self, client: httpx.Client, feed: str) -> list[dict]:
        response = client.get(f"{BASE_URL}/api/{feed}", params={"format": "json"})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"unexpected payload from {feed}: {type(payload).__name__}")
        return payload

    def discover(self, client: httpx.Client) -> list[DiscoveredDocument]:
        """List every in-scope CBN publication.

        A feed that fails is logged and skipped, so one broken endpoint never
        hides the rest of the library.
        """
        by_url: dict[str, DiscoveredDocument] = {}
        feed_failures = 0
        for feed, category in self.feeds.items():
            try:
                records = self._fetch_feed(client, feed)
            except Exception as exc:
                feed_failures += 1
                logger.warning("CBN feed %s failed: %s", feed, exc)
                continue
            for record in records:
                url = canonical_url(str(record.get("link") or ""))
                if not url:
                    continue
                key = url.lower()
                existing = by_url.get(key)
                if existing is not None:
                    if feed not in existing.feeds:
                        existing.feeds.append(feed)
                    if not existing.category and category:
                        existing.category = category
                    continue
                title = re.sub(r"\s+", " ", str(record.get("title") or "")).strip()
                if not title:
                    continue
                reference = re.sub(r"\s+", " ", str(record.get("refNo") or "")).strip()
                doc_type = classify_doc_type(title)
                published = parse_day_first_date(str(record.get("documentDate") or ""))
                status, note = _status_for(title, doc_type)
                by_url[key] = DiscoveredDocument(
                    source=self.name,
                    issuer="CBN",
                    url=url,
                    title=title,
                    published_date=published,
                    reference=reference,
                    category=category or _reference_category(reference),
                    doc_type=doc_type,
                    keywords=re.sub(r"\s+", " ", str(record.get("keywords") or "")).strip(" ,"),
                    feeds=[feed],
                    media_type="pdf",
                    version_hint=str(record.get("filesize") or "").strip(),
                    status=status,
                    status_note=note or LATER_CHANGES.get((str(published), reference), ""),
                )

        if feed_failures == len(self.feeds):
            raise RuntimeError("every CBN listing feed failed; the site may be down")
        self.last_discovery_partial = feed_failures > 0

        documents = [d for d in by_url.values() if self._in_scope(d)]
        documents = self._latest_lists_only(documents)
        for doc in documents:
            if not doc.category:
                doc.category = "General"
        logger.info("CBN: %d in-scope publications from %d listings", len(documents), len(by_url))
        return documents

    def is_excluded(self, url: str, title: str) -> bool:
        """True for market notices and housekeeping that are not rules."""
        return bool(_NOISE.search(title)) and not _ALWAYS_KEEP.search(title)

    @staticmethod
    def _in_scope(doc: DiscoveredDocument) -> bool:
        if _NOISE.search(doc.title) and not _ALWAYS_KEEP.search(doc.title):
            return False
        if set(doc.feeds) <= _INSTRUMENTS_ONLY_FEEDS:
            return doc.doc_type in {"regulation", "framework", "guideline", "policy", "code"}
        return True

    @staticmethod
    def _latest_lists_only(documents: list[DiscoveredDocument]) -> list[DiscoveredDocument]:
        """Keep only the newest edition of each "List of ..." publication."""
        newest: dict[str, DiscoveredDocument] = {}
        others: list[DiscoveredDocument] = []
        for doc in documents:
            if doc.doc_type != "list":
                others.append(doc)
                continue
            family = _list_family(doc.title)
            current = newest.get(family)
            if current is None or (doc.published_date or date.min) > (
                current.published_date or date.min
            ):
                newest[family] = doc
        return others + list(newest.values())
