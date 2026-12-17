"""Shared fixtures.

Every fixture is hermetic: no network, no model download, no API key. The
regulators' websites are replaced by an in-memory :class:`FakeRegulator` served
through ``httpx.MockTransport``, PDFs are generated on the fly, and the
:class:`HashingEmbedder` stands in for the real embedding model.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Iterator
from datetime import date
from io import BytesIO
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings, get_settings  # noqa: E402
from src.db.session import Database  # noqa: E402
from src.retrieval.embedder import HashingEmbedder  # noqa: E402
from src.retrieval.manager import IndexManager  # noqa: E402
from src.sources.base import DiscoveredDocument  # noqa: E402
from src.sync.pipeline import SyncPipeline  # noqa: E402

BASE = "https://regulator.test"


def make_pdf(pages: list[str]) -> bytes:
    """Build a text PDF with one string per page (lines split on newlines)."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for line in text.splitlines():
            pdf.multi_cell(0, 6, line or " ", new_x="LMARGIN", new_y="NEXT")
    buffer = BytesIO()
    pdf.output(buffer)
    return buffer.getvalue()


DATA_ACT_PAGES = [
    "TEST DATA PROTECTION ACT, 2023\n\nPART I - PRELIMINARY\n\n"
    "1. Objectives\nThe objectives of this Act are to safeguard the fundamental rights "
    "and freedoms of data subjects and to regulate the processing of personal data.",
    "PART VII - DATA SECURITY\n\n40. Personal data breaches\n"
    "(2) A data controller shall, within 72 hours of becoming aware of a breach which is "
    "likely to result in a risk to the rights and freedoms of individuals, notify the "
    "Commission of the breach and describe the nature of the breach.\n"
    "(3) Where the breach is likely to result in a high risk, the controller shall "
    "immediately communicate the breach to the data subject in plain and clear language.",
]

TIERS_CIRCULAR_PAGES = [
    "CIRCULAR TO ALL BANKS AND OTHER FINANCIAL INSTITUTIONS\n\n"
    "3.1 Tier 1 accounts\nA Tier 1 account shall have a maximum single deposit of N50,000 "
    "and a maximum cumulative balance of N300,000. Customers may open Tier 1 accounts with "
    "basic customer information only.\n\n"
    "3.2 Tier 2 accounts\nA Tier 2 account shall have a maximum single deposit of N100,000 "
    "and a maximum cumulative balance of N500,000, and requires verification of the "
    "customer's Bank Verification Number.",
]

OLD_TIERS_PAGES = [
    "CIRCULAR ON ACCOUNT TIERS (SUPERSEDED EDITION)\n\n"
    "3.1 Tier 1 accounts\nA Tier 1 account shall have a maximum single deposit of N20,000 "
    "and a maximum cumulative balance of N200,000. Customers may open Tier 1 accounts with "
    "basic customer information only.",
]

NEWS_HTML = (
    "<h1>Commission fines a lender for data breach</h1>"
    "<p>The Commission imposed a fine of N10,000,000 on a digital lender after an "
    "investigation found that customer data was disclosed without a lawful basis.</p>"
)


class FakeRegulator:
    """A regulator website: listings for discovery plus files for download."""

    name = "fake"

    def __init__(self) -> None:
        self.last_discovery_partial = False
        self.files: dict[str, bytes] = {
            f"{BASE}/data-act.pdf": make_pdf(DATA_ACT_PAGES),
            f"{BASE}/tiers-2026.pdf": make_pdf(TIERS_CIRCULAR_PAGES),
            f"{BASE}/tiers-2014.pdf": make_pdf(OLD_TIERS_PAGES),
        }
        self.listing: list[DiscoveredDocument] = [
            DiscoveredDocument(
                source="fake",
                issuer="NDPC",
                url=f"{BASE}/data-act.pdf",
                title="Test Data Protection Act, 2023",
                published_date=date(2023, 6, 12),
                doc_type="act",
                category="Data Protection Law",
                version_hint="v1",
            ),
            DiscoveredDocument(
                source="fake",
                issuer="CBN",
                url=f"{BASE}/tiers-2026.pdf",
                title="Revised Three-Tiered KYC Requirements",
                published_date=date(2026, 3, 2),
                reference="FPR/DIR/GEN/CIR/07/099",
                doc_type="circular",
                category="Financial Policy & Regulation",
                version_hint="v1",
            ),
            DiscoveredDocument(
                source="fake",
                issuer="CBN",
                url=f"{BASE}/tiers-2014.pdf",
                title="Three-Tiered KYC Requirements (2014)",
                published_date=date(2014, 1, 20),
                reference="FPR/DIR/GEN/CIR/01/012",
                doc_type="circular",
                category="Financial Policy & Regulation",
                status="superseded",
                status_note="Replaced by the 2026 revision.",
                version_hint="v1",
            ),
            DiscoveredDocument(
                source="fake",
                issuer="NDPC",
                url=f"{BASE}/news/fine",
                title="Commission fines a lender for data breach",
                published_date=date(2026, 11, 2),
                doc_type="news",
                category="News",
                media_type="html",
                inline_content=NEWS_HTML,
            ),
        ]
        self.requests: list[str] = []

    def discover(self, client: httpx.Client) -> list[DiscoveredDocument]:
        return [dataclasses.replace(doc, feeds=list(doc.feeds)) for doc in self.listing]

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.files:
            return httpx.Response(
                200, content=self.files[url], headers={"content-type": "application/pdf"}
            )
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointing at a throwaway database and data directory."""
    return dataclasses.replace(
        get_settings(),
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=tmp_path / "data",
        embedding_backend="hashing",
        enable_reranker=False,
        llm_provider="stub",
        llm_api_key="",
        llm_model="",
        sync_enabled=False,
        sync_workers=2,
        ocr_enabled=False,
        admin_token="test-admin-token",
        rate_limit_requests=1000,
        daily_request_cap=0,
        retrieval_top_k=5,
        max_chunks_per_document=3,
        cors_origins=["*"],
        web_dist_dir=tmp_path / "no-web",
    )


@pytest.fixture
def db(settings: Settings) -> Database:
    """An empty database."""
    return Database(settings.database_url)


@pytest.fixture
def regulator() -> FakeRegulator:
    """A fake regulator website."""
    return FakeRegulator()


@pytest.fixture
def embedder() -> HashingEmbedder:
    """The download-free embedder."""
    return HashingEmbedder()


def make_pipeline(
    db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> SyncPipeline:
    """A pipeline wired to the fake regulator."""
    return SyncPipeline(
        db, settings, embedder=embedder, sources=[regulator], client=regulator.client()
    )


@pytest.fixture
def synced_db(
    db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> Database:
    """A database after one successful sync of the fake regulator."""
    make_pipeline(db, settings, regulator, embedder).run(trigger="test")
    return db


@pytest.fixture
def index_manager(
    synced_db: Database, settings: Settings, embedder: HashingEmbedder
) -> Iterator[IndexManager]:
    """An index over the synced corpus."""
    manager = IndexManager(synced_db, settings, embedder=embedder)
    manager.reload(force=True)
    yield manager
    manager.stop()
