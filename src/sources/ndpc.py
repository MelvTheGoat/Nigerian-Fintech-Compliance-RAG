"""Nigeria Data Protection Commission crawler.

ndpc.gov.ng is a WordPress site. Its HTML front end is frequently unavailable
to automated clients, but the WordPress REST API (``/wp-json/wp/v2/...``) and
the files under ``/wp-content/uploads/`` are served directly. This crawler
therefore reads:

* ``/media`` — the upload library, for PDFs (the Act, the GAID, guidance
  notices, annual reports);
* ``/pages`` — page bodies, both as documents in their own right and for PDF
  links that are not in the media library (the NDPA 2023 itself is one);
* ``/posts`` — the Commission's news releases, including enforcement actions.

Core instruments get curated titles, dates and status (see :data:`CURATED`),
because upload filenames like ``NDP-ACT-GAID-2025-MARCH-20TH.pdf`` make poor
citations.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import date
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from src.sources.base import DiscoveredDocument, classify_doc_type

logger = logging.getLogger(__name__)

BASE_URL = "https://ndpc.gov.ng"
API = f"{BASE_URL}/wp-json/wp/v2"

#: Filename (lower case) -> curated metadata for the instruments that matter most.
CURATED: dict[str, dict[str, Any]] = {
    "nigeria_data_protection_act_2023.pdf": {
        "title": "Nigeria Data Protection Act, 2023",
        "doc_type": "act",
        "published_date": date(2023, 6, 12),
        "category": "Data Protection Law",
    },
    "ndp-act-gaid-2025-march-20th.pdf": {
        "title": "Nigeria Data Protection Act General Application and Implementation "
        "Directive (GAID) 2025",
        "doc_type": "directive",
        "published_date": date(2025, 3, 20),
        "reference": "NDPC/NDP ACT-GAID/01/2025",
        "category": "Data Protection Law",
    },
    "updated-guidance-notice-on-registtration-2024.pdf": {
        "title": "Guidance Notice on the Registration of Data Controllers and Data "
        "Processors of Major Importance (2024)",
        "doc_type": "guidance",
        "published_date": date(2024, 12, 19),
        "reference": "NDPC/HQ/GN/VOL.03/B/24",
        "category": "Registration & Compliance",
    },
    "guidance-notice-on-cpd-for-data-protection-officers.pdf": {
        "title": "Guidance Notice on Continuous Professional Development for Data "
        "Protection Officers",
        "doc_type": "guidance",
        "published_date": date(2026, 6, 26),
        "category": "Registration & Compliance",
    },
    "nigeriadataprotectionregulation.pdf": {
        "title": "Nigeria Data Protection Regulation (NDPR) 2019",
        "doc_type": "regulation",
        "published_date": date(2019, 1, 25),
        "category": "Data Protection Law",
        "status": "superseded",
        "status_note": "Issued by NITDA before the Nigeria Data Protection Act 2023. The Act "
        "and the GAID 2025 now govern; use this for historical context only.",
    },
    "hhnitda_compiled-ndpr-draft-2020-2021_0701.pdf": {
        "title": "NDPR Implementation Framework (NITDA)",
        "doc_type": "framework",
        "published_date": date(2020, 11, 1),
        "category": "Data Protection Law",
        "status": "superseded",
        "status_note": "Implementation framework for the NDPR 2019, which predates the Nigeria "
        "Data Protection Act 2023; use for historical context only.",
    },
    "guidelinesforimplementationofndprinpublicinstitutionsfinal11.pdf": {
        "title": "Guidelines for the Implementation of the NDPR in Public Institutions",
        "doc_type": "guideline",
        "category": "Public Sector",
        "status": "superseded",
        "status_note": "Issued under the NDPR 2019, before the Nigeria Data Protection Act 2023.",
    },
    "public_sector_data_protection_compliance_circular.pdf": {
        "title": "Public Sector Data Protection Compliance Circular",
        "doc_type": "circular",
        "category": "Public Sector",
    },
    "annualreport2023.pdf": {"title": "NDPC Annual Report 2023", "doc_type": "report"},
    "ndpc-annual-report-2024.pdf": {"title": "NDPC Annual Report 2024", "doc_type": "report"},
    "ndpc-annual-report-2025-1.pdf": {"title": "NDPC Annual Report 2025", "doc_type": "report"},
    "guidance_notice.pdf": {
        "title": "Guidance Notice on the Filing of Data Protection Compliance Audit Returns "
        "(CAR) for 2022",
        "doc_type": "guidance",
        "category": "Registration & Compliance",
    },
    "registration.pdf": {
        "title": "Guidance Notice on the Registration of Data Controllers and Data "
        "Processors of Major Importance (first edition)",
        "doc_type": "guidance",
        "category": "Registration & Compliance",
        "status": "superseded",
        "status_note": "An updated edition of this guidance notice was issued on 19 December 2024.",
    },
    "coc.pdf": {
        "title": "Code of Conduct for Data Protection Compliance Organisations (DPCOs) 2023",
        "doc_type": "code",
        "category": "Registration & Compliance",
    },
    "srap.pdf": {
        "title": "Nigeria Data Protection Strategic Roadmap and Action Plan (NDP-SRAP) 2023-2027",
        "doc_type": "policy",
        "category": "Data Protection Strategy",
    },
    "ndpr-lite-performance-report-2o19-2o2o.pdf": {
        "title": "Nigeria Data Protection Regulation Performance Report 2019-2020 (NITDA)",
        "doc_type": "report",
    },
}

#: Uploads that are not regulatory content in English, or were written by
#: someone other than the regulator (a civil-society survey, a ministry policy).
_EXCLUDE = re.compile(
    r"book_ndpact_(hausa|igbo|yoruba)|agenda|data_protection_bill|journal|bulletin|"
    r"annual-report-\d{4}-1-1\.pdf$|dpa-report-\d*\.pdf$|"
    r"national_digital_economy_policy",
    re.I,
)

_TAG = re.compile(r"<[^>]+>")
_ANCHOR = re.compile(r"""<a\b[^>]*href=["']([^"']+\.pdf)["'][^>]*>(.*?)</a>""", re.I | re.S)
#: Upload URLs embedded anywhere in a page body, including JSON-escaped widget
#: settings (``https:\/\/ndpc.gov.ng\/wp-content\/uploads\/...pdf``).
_ANY_UPLOAD_PDF = re.compile(r"""https?:(?:\\*/){2}[^"'\s<>]+?\.pdf""", re.I)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", value or ""))).strip()


def _normalise_upload_url(url: str) -> str:
    """Point bare-IP and http links at the canonical https://ndpc.gov.ng host."""
    parts = urlsplit(url.replace("\\", ""))
    path = parts.path
    if "/wp-content/uploads/" not in path:
        return url
    return urlunsplit(("https", "ndpc.gov.ng", path, "", ""))


def _upload_date(url: str) -> date | None:
    match = re.search(r"/uploads/(\d{4})/(\d{2})/", url)
    if not match:
        return None
    return date(int(match.group(1)), int(match.group(2)), 1)


def _title_from_filename(url: str) -> str:
    stem = url.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    stem = re.sub(r"[-_]+", " ", stem)
    stem = re.sub(r"\s+\d$", "", stem).strip()
    return stem[:1].upper() + stem[1:] if stem else "NDPC document"


def _iso_date(value: str) -> date | None:
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", value or "")
    return date(*(int(g) for g in match.groups())) if match else None


class NDPCSource:
    """Discovers publications, pages and news from the NDPC website."""

    name = "ndpc"

    def __init__(self, include_news: bool = True, include_pages: bool = True) -> None:
        """Choose which content types to collect.

        Args:
            include_news: Include news releases (``/posts``).
            include_pages: Include static site pages (``/pages``).
        """
        self.include_news = include_news
        self.include_pages = include_pages
        # Any failed request fails the whole discovery, so a listing is never partial.
        self.last_discovery_partial = False

    def _paged(self, client: httpx.Client, endpoint: str, **params: Any) -> list[dict]:
        items: list[dict] = []
        page = 1
        while True:
            response = client.get(
                f"{API}/{endpoint}", params={"per_page": 100, "page": page, **params}
            )
            if response.status_code == 400 and page > 1:
                break  # WordPress answers 400 past the last page
            response.raise_for_status()
            batch = response.json()
            if not isinstance(batch, list) or not batch:
                break
            items.extend(batch)
            total_pages = int(response.headers.get("x-wp-totalpages", "1") or 1)
            if page >= total_pages:
                break
            page += 1
        return items

    def is_excluded(self, url: str, title: str) -> bool:
        """True for translations, drafts, journals and third-party reports."""
        return bool(_EXCLUDE.search(url.rsplit("/", 1)[-1].lower()))

    def _pdf(
        self, url: str, title: str, published: date | None, feed: str, hint: str
    ) -> DiscoveredDocument | None:
        url = _normalise_upload_url(url)
        filename = url.rsplit("/", 1)[-1].lower()
        if _EXCLUDE.search(filename):
            return None
        curated = CURATED.get(filename, {})
        title = re.sub(r"\s*\(\d+\)$", "", curated.get("title") or title or "").strip()
        placeholder = not title or title.replace(" ", "").lower() in filename.replace(
            "-", ""
        ).replace("_", "")
        if placeholder:
            title = _title_from_filename(url)
        doc_type = curated.get("doc_type") or classify_doc_type(title)
        return DiscoveredDocument(
            source=self.name,
            issuer="NDPC",
            url=url,
            title=title,
            published_date=curated.get("published_date") or published or _upload_date(url),
            reference=curated.get("reference", ""),
            category=curated.get("category", "Data Protection"),
            doc_type=doc_type,
            feeds=[feed],
            media_type="pdf",
            version_hint=hint,
            status=curated.get("status", "active"),
            status_note=curated.get("status_note", ""),
            title_is_placeholder=placeholder and "title" not in curated,
        )

    def discover(self, client: httpx.Client) -> list[DiscoveredDocument]:
        """List every in-scope NDPC publication, page and news release."""
        found: dict[str, DiscoveredDocument] = {}

        def add(doc: DiscoveredDocument | None) -> None:
            if doc is None:
                return
            key = doc.url.lower()
            if key in found:
                if doc.feeds[0] not in found[key].feeds:
                    found[key].feeds.extend(doc.feeds)
                return
            found[key] = doc

        media = self._paged(client, "media")
        for item in media:
            if item.get("mime_type") != "application/pdf":
                continue
            add(
                self._pdf(
                    str(item.get("source_url") or ""),
                    _clean_text(str((item.get("title") or {}).get("rendered") or "")),
                    _iso_date(str(item.get("date") or "")),
                    "media",
                    str(item.get("modified") or ""),
                )
            )

        pages = self._paged(client, "pages")
        for page in pages:
            content = str((page.get("content") or {}).get("rendered") or "")
            for href, label in _ANCHOR.findall(content):
                label = _clean_text(label)
                generic = not label or label.lower() in {"download", "click here", "here", "view"}
                add(self._pdf(href, "" if generic else label, None, "pages", ""))
            for raw in _ANY_UPLOAD_PDF.findall(content):
                add(self._pdf(raw.replace("\\", ""), "", None, "pages", ""))
            if self.include_pages:
                add(self._html_item(page, "web_page", "pages"))

        if self.include_news:
            for post in self._paged(client, "posts"):
                add(self._html_item(post, "news", "posts"))

        documents = list(found.values())
        logger.info("NDPC: %d in-scope items", len(documents))
        return documents

    def _html_item(self, item: dict, doc_type: str, feed: str) -> DiscoveredDocument | None:
        link = str(item.get("link") or "")
        body = str((item.get("content") or {}).get("rendered") or "")
        title = _clean_text(str((item.get("title") or {}).get("rendered") or ""))
        if not link or not title or len(_clean_text(body)) < 400:
            return None
        return DiscoveredDocument(
            source=self.name,
            issuer="NDPC",
            url=link,
            title=title,
            published_date=_iso_date(str(item.get("date") or "")),
            category="News & Enforcement" if doc_type == "news" else "Data Protection",
            doc_type=doc_type,
            feeds=[feed],
            media_type="html",
            version_hint=str(item.get("modified") or ""),
            inline_content=f"<h1>{html.escape(title)}</h1>\n{body}",
        )
