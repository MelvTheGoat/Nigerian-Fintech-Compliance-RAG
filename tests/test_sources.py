"""The CBN and NDPC crawlers, against recorded-shape API responses."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import httpx
import pytest

from src.sources.cbn import CBNSource, canonical_url
from src.sources.ndpc import NDPCSource

Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# ----------------------------------------------------------------------- CBN
CBN_RECORDS: dict[str, list[dict[str, Any]]] = {
    "GetPSMDGuidelines": [
        {
            "link": "/Out/2024/CCD/Risk Based Cybersecurity Framework.pdf",
            "title": "Risk-Based  Cybersecurity Framework and Guidelines for DMBs and PSBs",
            "refNo": "PSM/DIR/PUB/CIR/001/005",
            "documentDate": "31/05/2024",
            "keywords": "cyber, security, ",
            "filesize": "1.2 MB",
        },
        {
            "link": "/Out/2024/FMD/Treasury Bills Auction Results.pdf",
            "title": "Treasury Bills Auction Results",
            "documentDate": "02/01/2024",
        },
        {"link": "/Out/2024/notes.docx", "title": "Not a PDF", "documentDate": "01/01/2024"},
    ],
    "GetPSMDCirculars": [
        # The same publication listed in a second feed keeps its first category.
        {
            "link": "/Out/2024/CCD/Risk Based Cybersecurity Framework.pdf",
            "title": "Risk-Based Cybersecurity Framework and Guidelines for DMBs and PSBs",
            "documentDate": "31/05/2024",
        },
        {
            "link": "../out/2023/ccd/Exposure Draft of the Guidelines on Open Banking.pdf",
            "title": "Exposure Draft of the Guidelines on Open Banking",
            "documentDate": "15/03/2023",
        },
    ],
}


def _cbn_handler(failing: set[str]) -> Handler:
    def handle(request: httpx.Request) -> httpx.Response:
        feed = request.url.path.rsplit("/", 1)[-1]
        if feed in failing:
            return httpx.Response(500)
        return httpx.Response(200, json=CBN_RECORDS.get(feed, []))

    return handle


def _cbn(feeds: list[str]) -> CBNSource:
    return CBNSource(feeds={f: "Payments System" for f in feeds})


def test_cbn_lists_in_scope_pdfs_with_metadata() -> None:
    source = _cbn(["GetPSMDGuidelines", "GetPSMDCirculars"])
    with _client(_cbn_handler(set())) as client:
        docs = {d.title: d for d in source.discover(client)}
    assert source.last_discovery_partial is False
    assert set(docs) == {
        "Risk-Based Cybersecurity Framework and Guidelines for DMBs and PSBs",
        "Exposure Draft of the Guidelines on Open Banking",
    }
    framework = docs["Risk-Based Cybersecurity Framework and Guidelines for DMBs and PSBs"]
    assert framework.url == (
        "https://www.cbn.gov.ng/Out/2024/CCD/Risk%20Based%20Cybersecurity%20Framework.pdf"
    )
    assert framework.reference == "PSM/DIR/PUB/CIR/001/005"
    assert framework.published_date == date(2024, 5, 31)
    assert framework.doc_type == "framework"
    assert framework.keywords == "cyber, security"
    assert framework.feeds == ["GetPSMDGuidelines", "GetPSMDCirculars"]
    draft = docs["Exposure Draft of the Guidelines on Open Banking"]
    assert draft.doc_type == "exposure_draft"
    assert draft.url.startswith("https://www.cbn.gov.ng/out/2023/ccd/")


def test_cbn_notes_what_later_changed_a_circular() -> None:
    def handle(_request: httpx.Request) -> httpx.Response:
        shared = {"refNo": "FPR/DIR/GEN/CIR/01/004", "title": "Circular to all Banks"}
        return httpx.Response(
            200,
            json=[
                {**shared, "link": "/Out/2014/a.pdf", "documentDate": "28/02/2014"},
                {**shared, "link": "/Out/2015/b.pdf", "documentDate": "11/03/2015"},
            ],
        )

    with _client(handle) as client:
        reviewed, other = _cbn(["GetPSMDCirculars"]).discover(client)
    assert reviewed.status == "active"
    assert "FPR/DIR/CIR/GEN/06/002 of July 2016" in reviewed.status_note
    assert other.status_note == ""  # the number was used twice


def test_cbn_marks_a_listing_with_a_failed_feed_as_partial() -> None:
    source = _cbn(["GetPSMDGuidelines", "GetPSMDCirculars"])
    with _client(_cbn_handler({"GetPSMDCirculars"})) as client:
        docs = source.discover(client)
    assert source.last_discovery_partial is True
    assert [d.title for d in docs] == [
        "Risk-Based Cybersecurity Framework and Guidelines for DMBs and PSBs"
    ]


def test_cbn_raises_when_every_feed_fails() -> None:
    source = _cbn(["GetPSMDGuidelines", "GetPSMDCirculars"])
    handler = _cbn_handler({"GetPSMDGuidelines", "GetPSMDCirculars"})
    with (
        _client(handler) as client,
        pytest.raises(RuntimeError, match="every CBN listing feed failed"),
    ):
        source.discover(client)


def test_cbn_scope_rules() -> None:
    source = CBNSource()
    assert source.is_excluded("x.pdf", "Treasury Bills Auction Results")
    assert not source.is_excluded("x.pdf", "Guidelines on Treasury Bills Auction")
    assert not source.is_excluded("x.pdf", "Guidelines for Contactless Payments")


def test_canonical_url_handles_listing_quirks() -> None:
    assert canonical_url("") is None
    assert canonical_url("/Out/2024/page.html") is None
    assert canonical_url('<a href="/Out/A%20B.pdf">x</a>') == "https://www.cbn.gov.ng/Out/A%20B.pdf"


# ---------------------------------------------------------------------- NDPC
NDPA_URL = "http://102.89.1.1/wp-content/uploads/2024/02/Nigeria_Data_Protection_Act_2023.pdf"
LONG_BODY = "<p>" + "The Commission reminds data controllers of their obligations. " * 10 + "</p>"


def _ndpc_handler(fail_posts: bool = False) -> Handler:
    media_pages = [
        [
            {
                "mime_type": "application/pdf",
                "source_url": NDPA_URL,
                "title": {"rendered": "x"},
                "date": "2024-02-10T09:00:00",
                "modified": "2024-02-11T09:00:00",
            },
            {"mime_type": "image/png", "source_url": "https://ndpc.gov.ng/logo.png"},
        ],
        [
            {
                "mime_type": "application/pdf",
                "source_url": "https://ndpc.gov.ng/wp-content/uploads/2025/05/Hausa_book_ndpact_hausa.pdf",
                "title": {"rendered": "NDP Act in Hausa"},
                "date": "2025-05-01T00:00:00",
            },
        ],
    ]
    pages = [
        {
            "link": "https://ndpc.gov.ng/resources/",
            "title": {"rendered": "Resources"},
            "date": "2024-01-01T00:00:00",
            "content": {
                "rendered": '<a href="https://ndpc.gov.ng/wp-content/uploads/2023/09/'
                'GuidanceNoticeOnDPOs.pdf">Download</a>' + LONG_BODY
            },
        }
    ]
    posts = [
        {
            "link": "https://ndpc.gov.ng/news/fine/",
            "title": {"rendered": "Commission fines a lender &#8211; N10m"},
            "date": "2026-11-02T10:00:00",
            "modified": "2026-11-02T11:00:00",
            "content": {"rendered": LONG_BODY},
        },
        {
            "link": "https://ndpc.gov.ng/news/short/",
            "title": {"rendered": "Too short to index"},
            "date": "2026-11-03T10:00:00",
            "content": {"rendered": "<p>Brief.</p>"},
        },
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        page = int(request.url.params.get("page", "1"))
        if endpoint == "media":
            if page > len(media_pages):
                return httpx.Response(400)
            return httpx.Response(200, json=media_pages[page - 1], headers={"X-WP-TotalPages": "2"})
        if endpoint == "pages":
            return httpx.Response(200, json=pages)
        if endpoint == "posts":
            return httpx.Response(503) if fail_posts else httpx.Response(200, json=posts)
        return httpx.Response(404)

    return handle


def test_ndpc_lists_pdfs_pages_and_news() -> None:
    source = NDPCSource()
    with _client(_ndpc_handler()) as client:
        docs = {d.url: d for d in source.discover(client)}

    ndpa = docs[
        "https://ndpc.gov.ng/wp-content/uploads/2024/02/Nigeria_Data_Protection_Act_2023.pdf"
    ]
    assert ndpa.title == "Nigeria Data Protection Act, 2023"  # curated
    assert ndpa.doc_type == "act"
    assert ndpa.published_date == date(2023, 6, 12)
    assert ndpa.version_hint == "2024-02-11T09:00:00"

    notice = docs["https://ndpc.gov.ng/wp-content/uploads/2023/09/GuidanceNoticeOnDPOs.pdf"]
    assert notice.title == "Guidance Notice On DPOs"  # from the file name, the label was generic
    assert notice.published_date == date(2023, 9, 1)
    assert notice.title_is_placeholder

    news = docs["https://ndpc.gov.ng/news/fine/"]
    assert news.doc_type == "news"
    assert news.media_type == "html"
    assert news.title == "Commission fines a lender – N10m"
    assert "https://ndpc.gov.ng/news/short/" not in docs

    assert not any("hausa" in url.lower() for url in docs)  # translations are out of scope
    assert source.last_discovery_partial is False


def test_ndpc_fails_whole_discovery_on_an_error() -> None:
    with _client(_ndpc_handler(fail_posts=True)) as client, pytest.raises(httpx.HTTPStatusError):
        NDPCSource().discover(client)
