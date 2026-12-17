"""Linking documents to the newer publications that replace them."""

from __future__ import annotations

import dataclasses
from datetime import date

from fastapi.testclient import TestClient
from sqlalchemy import select

from src.api.main import Services, create_app
from src.config import Settings
from src.db.models import CorpusEvent, Document
from src.db.session import Database
from src.generation.providers import StubProvider
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.manager import IndexManager
from src.sync.editions import (
    DocRecord,
    edition_links,
    find_statements,
    resolve_links,
    statement_links,
    title_tokens,
)
from tests.conftest import BASE, TIERS_CIRCULAR_PAGES, FakeRegulator, make_pdf, make_pipeline


def doc(
    id: str,
    title: str,
    published: date,
    doc_type: str = "guideline",
    reference: str = "",
    issuer: str = "CBN",
) -> DocRecord:
    return DocRecord(id, issuer, title, reference, doc_type, published)


# --------------------------------------------------------------- statements
def test_statements_are_found_across_line_breaks() -> None:
    text = (
        "1.4 Commencement\nThis framework replaces the Risk-based Cybersecurity\n"
        "Framework and Guidelines for Deposit Money Banks issued in October 2018. It applies"
    )
    assert find_statements(text) == [
        "the Risk-based Cybersecurity Framework and Guidelines for Deposit Money Banks "
        "issued in October 2018"
    ]


def test_negated_and_partial_statements_are_ignored() -> None:
    text = (
        "This clarification does not replace or supersede the Baseline Standards. "
        "The provisions of this circular supersede the provisions of section (1) of the "
        "Operational Guidelines."
    )
    assert find_statements(text) == []


def test_reference_abbreviation_does_not_end_the_statement() -> None:
    text = "This Circular supersedes the earlier circular (Ref No. FPR/DIR/PUB/CIR/001/004)."
    assert "FPR/DIR/PUB/CIR/001/004" in find_statements(text)[0]


def test_statement_names_a_document_by_reference() -> None:
    old = doc("old", "Circular on Dormant Accounts", date(2025, 2, 17), "circular", "FPR/DIR/1/4")
    other = doc("other", "Something Else Entirely", date(2025, 2, 17), "circular", "FPR/DIR/1/5")
    new = doc("new", "Guidelines on Dormant Accounts", date(2026, 3, 12))
    links = statement_links(
        [old, other, new], {"new": ["the earlier circular (Ref No FPR/DIR/1/4) on the subject"]}
    )
    assert [(link.old_id, link.new_id, link.rule) for link in links] == [
        ("old", "new", "statement")
    ]


def test_statement_names_a_document_by_title_and_year() -> None:
    v2016 = doc(
        "v2016", "Guidelines on Operations of Electronic Payment Channels", date(2016, 5, 3)
    )
    v2011 = doc(
        "v2011", "Guidelines on Operations of Electronic Payment Channels", date(2011, 1, 9)
    )
    new = doc("new", "Guidelines on Operations of Electronic Payment Channels", date(2020, 5, 31))
    statements = {
        "new": ["the Guidelines on Operations of Electronic Payment Channels in Nigeria (2016)"]
    }
    links = statement_links([v2011, v2016, new], statements)
    assert [link.old_id for link in links] == ["v2016"]


def test_statement_names_a_document_by_date_and_subject() -> None:
    old = doc("old", "Daily Returns on Interbank Placements", date(2009, 7, 15), "circular")
    unrelated = doc("unrelated", "Fiscal Policy Measures", date(2009, 7, 15), "circular")
    new = doc("new", "Daily Returns on Interbank Placements", date(2009, 8, 6), "circular")
    links = statement_links(
        [old, unrelated, new], {"new": ["our earlier Circular of July 15, 2009"]}
    )
    assert [link.old_id for link in links] == ["old"]


def test_a_document_cannot_replace_a_later_one() -> None:
    later = doc("later", "Guidelines for Finance Companies in Nigeria", date(2020, 1, 1))
    new = doc("new", "Guidelines for Finance Companies in Nigeria", date(2014, 7, 9))
    statements = {"new": ["the Guidelines for Finance Companies in Nigeria"]}
    assert statement_links([later, new], statements) == []


# ----------------------------------------------------------------- editions
def test_editions_are_linked_to_the_latest() -> None:
    v1 = doc("v1", "Guidelines for Contactless Payments in Nigeria", date(2022, 10, 25))
    v2 = doc("v2", "Revised Guidelines for Contactless Payments", date(2023, 6, 27))
    v3 = doc("v3", "Guidelines for Contactless Payments in Nigeria", date(2025, 1, 2))
    links = {link.old_id: link.new_id for link in edition_links([v1, v2, v3])}
    assert links == {"v1": "v3", "v2": "v3"}


def test_parts_additions_and_amendments_are_not_editions() -> None:
    pairs = [
        ("Receipt of Diaspora Remittances: Operational Guidelines Part 1", "... Part 2"),
        ("Guidelines on Agent Banking", "Additional Guidelines on Agent Banking"),
        ("Guidelines on Agent Banking", "Amendment to the Guidelines on Agent Banking"),
        ("Guidelines on Agent Banking", "RE: Guidelines on Agent Banking"),
    ]
    for first, second in pairs:
        second = second.replace("...", first.rsplit(" Part", 1)[0])
        docs = [doc("a", first, date(2020, 1, 1)), doc("b", second, date(2021, 1, 1))]
        assert edition_links(docs) == [], (first, second)


def test_editions_need_the_same_issuer_and_an_instrument_type() -> None:
    title = "Guidelines on the Processing of Personal Data in Banking"
    cross_issuer = [
        doc("a", title, date(2020, 1, 1)),
        doc("b", title, date(2021, 1, 1), issuer="NDPC"),
    ]
    news = [doc("a", title, date(2020, 1, 1), "news"), doc("b", title, date(2021, 1, 1), "news")]
    assert edition_links(cross_issuer) == []
    assert edition_links(news) == []


def test_title_tokens_ignore_years_plurals_and_edition_words() -> None:
    assert title_tokens("Revised Guidelines for Bureaux De Change (2024)") == title_tokens(
        "Guideline for Bureau de Change"
    )


def test_statement_wins_over_title() -> None:
    a = doc("a", "Guidelines on Mobile Money Services", date(2015, 1, 1))
    b = doc("b", "Guidelines on Mobile Money Services", date(2018, 1, 1))
    c = doc("c", "Framework for Mobile Money Services", date(2019, 1, 1))
    links = resolve_links([a, b, c], {"c": ["the Guidelines on Mobile Money Services (2015)"]})
    assert links["a"].new_id == "c"
    assert links["a"].rule == "statement"
    # The 2018 edition is not what the statement names, and the titles differ.
    assert "b" not in links


# ------------------------------------------------------------- in a sync run
def _replace_by_statement(regulator: FakeRegulator) -> None:
    """Drop the old circular's curated status and let the new one say it replaces it."""
    regulator.listing = [
        dataclasses.replace(d, status="active", status_note="") if "2014" in d.url else d
        for d in regulator.listing
    ]
    pages = [
        TIERS_CIRCULAR_PAGES[0]
        + "\n\nThis circular supersedes the circular Ref FPR/DIR/GEN/CIR/01/012 on the subject."
    ]
    regulator.files[f"{BASE}/tiers-2026.pdf"] = make_pdf(pages)


def test_sync_marks_the_replaced_document(
    db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    _replace_by_statement(regulator)
    summary = make_pipeline(db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["relinked"] == 1

    with db.session() as session:
        old = session.execute(
            select(Document).where(Document.url == f"{BASE}/tiers-2014.pdf")
        ).scalar_one()
        new = session.execute(
            select(Document).where(Document.url == f"{BASE}/tiers-2026.pdf")
        ).scalar_one()
        assert old.status == "active"
        assert old.superseded_by == new.id
        assert old.effective_status == "superseded"
        assert old.to_summary()["status_note"].startswith(
            "Replaced by Revised Three-Tiered KYC Requirements (2 March 2026)"
        )
        kinds = [
            e.kind
            for e in session.execute(
                select(CorpusEvent).where(CorpusEvent.document_id == old.id)
            ).scalars()
        ]
        assert "superseded" in kinds
        old_id, new_id = old.id, new.id

    # A second run changes nothing.
    again = make_pipeline(db, settings, regulator, embedder).run(trigger="test")
    assert again["stats"]["relinked"] == 0

    # Search ranks it as superseded, and the library shows both directions.
    index = IndexManager(db, settings, embedder=embedder)
    services = Services(settings, db, index, StubProvider(), run_scheduler=False)
    with TestClient(create_app(settings, services)) as client:
        index.reload(force=True)
        hits = index.search("Tier 1 account maximum single deposit", top_k=5)
        assert {h.chunk.doc_id: h.chunk.status for h in hits}[old_id] == "superseded"

        detail = client.get(f"/api/documents/{old_id}").json()
        assert detail["status"] == "superseded"
        assert detail["replaced_by"]["id"] == new_id
        assert client.get(f"/api/documents/{new_id}").json()["replaces"][0]["id"] == old_id

        listed = client.get("/api/documents", params={"status": "superseded"}).json()
        assert [d["id"] for d in listed["items"]] == [old_id]
        current = client.get("/api/documents", params={"status": "active"}).json()
        assert old_id not in [d["id"] for d in current["items"]]
