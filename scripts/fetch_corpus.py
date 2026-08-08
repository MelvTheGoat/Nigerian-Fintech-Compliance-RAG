#!/usr/bin/env python3
"""Fetch Nigerian regulatory source documents into the corpus directory.

Nigerian regulator websites are frequently unreachable from automated clients:
they rate-limit, they sit behind interstitials, they move PDFs between paths on
redesign, and some networks block the ``.gov.ng`` zone outright. So this script
is written to **never block a build**. Anything it cannot fetch is recorded, and
``MANUAL_SOURCES.md`` is regenerated with the exact filename, URL and
destination path needed to place the document by hand.

Usage::

    python scripts/fetch_corpus.py                     # fetch into data/corpus
    python scripts/fetch_corpus.py --corpus data/other # different corpus
    python scripts/fetch_corpus.py --only ndpa-2023    # one document
    python scripts/fetch_corpus.py --list              # show sources, fetch none

Exit status is 0 whenever at least one document is available in the corpus,
including documents that were already present.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPO_ROOT  # noqa: E402

logger = logging.getLogger("fetch_corpus")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


@dataclass(frozen=True)
class Source:
    """A canonical regulatory document to retrieve.

    Attributes:
        doc_id: Stable identifier, also used by ``--only``.
        filename: Destination filename inside the corpus directory.
        title: Human title recorded in the corpus manifest.
        issuer: Publishing regulator.
        doc_type: ``act`` | ``regulation`` | ``guideline`` | ``circular`` | ``guidance``.
        effective_date: ISO date, empty when unknown.
        urls: Candidate URLs, tried in order. Mirrors help when a regulator
            reorganises its site.
        search_hint: What to search for if every URL fails, written into
            ``MANUAL_SOURCES.md``.
        notes: Why this document matters, for the manual instructions.
    """

    doc_id: str
    filename: str
    title: str
    issuer: str
    doc_type: str
    effective_date: str
    urls: tuple[str, ...]
    search_hint: str
    notes: str = ""
    replaces_sample: str = ""


# The canonical corpus. Extend this list to grow the corpus; nothing else needs
# to change. Sample summaries shipped in the repo are named in
# ``replaces_sample`` so the manual instructions can tell you what to delete.
SOURCES: tuple[Source, ...] = (
    Source(
        doc_id="ndpa-2023",
        filename="ndpa_2023.pdf",
        title="Nigeria Data Protection Act 2023",
        issuer="National Assembly / NDPC",
        doc_type="act",
        effective_date="2023-06-14",
        urls=(
            "https://ndpc.gov.ng/Files/Nigeria_Data_Protection_Act_2023.pdf",
            "https://placng.org/i/wp-content/uploads/2023/06/Nigeria-Data-Protection-Act-2023.pdf",
            "https://cert.gov.ng/ngcert/resources/Nigeria_Data_Protection_Act_2023.pdf",
        ),
        search_hint='"Nigeria Data Protection Act 2023" filetype:pdf site:ndpc.gov.ng',
        notes="The primary data protection statute. Breach notification, lawful bases, penalties.",
        replaces_sample="ndpa_2023.md",
    ),
    Source(
        doc_id="ndpc-gaid",
        filename="ndpc_gaid.pdf",
        title="NDPC General Application and Implementation Directive 2025",
        issuer="Nigeria Data Protection Commission",
        doc_type="guidance",
        effective_date="2025-03-19",
        urls=(
            "https://ndpc.gov.ng/Files/General_Application_and_Implementation_Directive.pdf",
            "https://ndpc.gov.ng/Files/GAID.pdf",
        ),
        search_hint='"General Application and Implementation Directive" NDPC filetype:pdf',
        notes="Operational guidance under the NDPA: registration tiers, audit filing, DPO rules.",
        replaces_sample="ndpc_gaid_guidance.md",
    ),
    Source(
        doc_id="cbn-tiered-kyc",
        filename="cbn_tiered_kyc.pdf",
        title="CBN Three-Tiered KYC Requirements",
        issuer="Central Bank of Nigeria",
        doc_type="circular",
        effective_date="2013-01-18",
        urls=(
            "https://www.cbn.gov.ng/out/2013/ccd/three%20tiered%20kyc%20requirements.pdf",
            "https://www.cbn.gov.ng/Out/2013/CCD/Three%20Tiered%20KYC%20Requirements.pdf",
        ),
        search_hint='"three tiered KYC requirements" site:cbn.gov.ng filetype:pdf',
        notes=(
            "Account tier limits. NOTE: the 2013 thresholds have been revised since; "
            "also fetch any later circular on tiered account limits."
        ),
        replaces_sample="cbn_tiered_kyc.md",
    ),
    Source(
        doc_id="cbn-aml-cft-2022",
        filename="cbn_aml_cft_regulations.pdf",
        title="CBN AML/CFT/CPF Regulations 2022",
        issuer="Central Bank of Nigeria",
        doc_type="regulation",
        effective_date="2022-09-01",
        urls=(
            "https://www.cbn.gov.ng/Out/2023/CCD/AML%20CFT%20CPF%20Regulations%202022.pdf",
            "https://www.cbn.gov.ng/Out/2022/CCD/AML-CFT-CPF%20Regulations%202022.pdf",
        ),
        search_hint='"AML CFT CPF Regulations 2022" site:cbn.gov.ng filetype:pdf',
        notes="CDD, PEPs, STR/CTR reporting thresholds and deadlines, record retention.",
        replaces_sample="cbn_aml_cft_regulations.md",
    ),
    Source(
        doc_id="cbn-cyber-psp",
        filename="cbn_cybersecurity_framework_psp.pdf",
        title="CBN Risk-Based Cybersecurity Framework for Payment Service Providers",
        issuer="Central Bank of Nigeria",
        doc_type="guideline",
        effective_date="2023-01-01",
        urls=(
            "https://www.cbn.gov.ng/Out/2022/PSMD/Risk%20Based%20Cybersecurity%20Framework.pdf",
            "https://www.cbn.gov.ng/Out/2022/PSMD/Exposure%20Draft%20-%20Risk%20Based%20"
            "Cybersecurity%20Framework.pdf",
        ),
        search_hint='"risk-based cybersecurity framework" payment services site:cbn.gov.ng',
        notes="Incident reporting deadlines, CISO requirements, penetration testing cadence.",
        replaces_sample="cbn_cybersecurity_framework_psp.md",
    ),
    Source(
        doc_id="cbn-psp-licensing",
        filename="cbn_psp_licensing.pdf",
        title="CBN New Licence Categorisation for the Nigerian Payments System",
        issuer="Central Bank of Nigeria",
        doc_type="guideline",
        effective_date="2021-08-01",
        urls=(
            "https://www.cbn.gov.ng/Out/2021/PSMD/Approved%20New%20License%20"
            "Categorisation%20Requirements.pdf",
            "https://www.cbn.gov.ng/Out/2020/PSMD/Licence%20Categorisation.pdf",
        ),
        search_hint='"new license categorisation" payments site:cbn.gov.ng filetype:pdf',
        notes="Capital requirements and permissible activities per licence category.",
        replaces_sample="cbn_psp_licensing.md",
    ),
    Source(
        doc_id="cbn-consumer-protection",
        filename="cbn_consumer_protection.pdf",
        title="CBN Consumer Protection Regulations",
        issuer="Central Bank of Nigeria",
        doc_type="regulation",
        effective_date="2019-12-20",
        urls=("https://www.cbn.gov.ng/Out/2019/CCD/CONSUMER%20PROTECTION%20REGULATIONS.pdf",),
        search_hint='"consumer protection regulations" site:cbn.gov.ng filetype:pdf',
        notes="Complaint handling timelines, disclosure and transparency obligations.",
    ),
)


@dataclass
class FetchOutcome:
    """What happened to one source.

    Attributes:
        source: The source that was attempted.
        status: ``fetched`` | ``present`` | ``failed`` | ``skipped``.
        path: Destination path when the file is available.
        detail: Error detail or extra information.
        attempts: Per-URL failure messages.
    """

    source: Source
    status: str
    path: Path | None = None
    detail: str = ""
    attempts: list[str] = field(default_factory=list)


def _looks_like_pdf(payload: bytes) -> bool:
    """True when the payload begins with the PDF magic number.

    Regulator sites often answer a missing PDF with an HTML error page and a
    200 status, so the content is checked rather than the status code.
    """
    return payload[:5] == b"%PDF-"


def fetch_source(source: Source, corpus_dir: Path, timeout: float, force: bool) -> FetchOutcome:
    """Attempt to download one source document.

    Args:
        source: The document to fetch.
        corpus_dir: Destination directory.
        timeout: Per-request timeout in seconds.
        force: Re-download even when the file already exists.

    Returns:
        The outcome. Never raises for network or HTTP problems.
    """
    import httpx

    destination = corpus_dir / source.filename
    if destination.exists() and not force:
        return FetchOutcome(source=source, status="present", path=destination)

    attempts: list[str] = []
    for url in source.urls:
        try:
            with httpx.Client(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
            ) as client:
                response = client.get(url)
            if response.status_code != 200:
                attempts.append(f"{url} -> HTTP {response.status_code}")
                continue
            payload = response.content
            if not _looks_like_pdf(payload):
                attempts.append(
                    f"{url} -> HTTP 200 but body is not a PDF "
                    f"({len(payload)} bytes, starts {payload[:16]!r})"
                )
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            logger.info("fetched %s (%.1f KB)", source.filename, len(payload) / 1024)
            return FetchOutcome(source=source, status="fetched", path=destination)
        except Exception as exc:
            attempts.append(f"{url} -> {type(exc).__name__}: {exc}")

    logger.warning("could not fetch %s; see MANUAL_SOURCES.md", source.doc_id)
    return FetchOutcome(
        source=source,
        status="failed",
        detail="all candidate URLs failed",
        attempts=attempts,
    )


def update_manifest(corpus_dir: Path, outcomes: list[FetchOutcome]) -> None:
    """Merge metadata for fetched PDFs into the corpus ``manifest.yaml``.

    PDFs cannot carry YAML front matter, so their citation metadata lives in the
    manifest. Existing entries are preserved so hand-curated corrections survive
    a re-run.

    Args:
        corpus_dir: Corpus directory.
        outcomes: Results of this run.
    """
    manifest_path = corpus_dir / "manifest.yaml"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            existing = loaded.get("documents", {}) if isinstance(loaded, dict) else {}
        except yaml.YAMLError:
            existing = {}

    for outcome in outcomes:
        if outcome.status not in {"fetched", "present"}:
            continue
        source = outcome.source
        entry = dict(existing.get(source.filename, {}))
        entry.update(
            {
                "doc_id": source.doc_id,
                "title": source.title,
                "issuer": source.issuer,
                "doc_type": source.doc_type,
                "effective_date": source.effective_date,
                "source_url": source.urls[0],
                # A real regulator PDF is authoritative; the shipped .md
                # summaries set this to false in their front matter.
                "authoritative": True,
            }
        )
        existing[source.filename] = entry

    if not existing:
        return

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "# Citation metadata for corpus documents.\n"
        "# Regenerated by scripts/fetch_corpus.py; hand edits to unknown keys are kept.\n"
        + yaml.safe_dump({"documents": existing}, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    logger.info("updated %s", manifest_path)


def write_manual_sources(outcomes: list[FetchOutcome], corpus_dir: Path, output_path: Path) -> None:
    """Write ``MANUAL_SOURCES.md`` describing everything that must be fetched by hand.

    Args:
        outcomes: Results of this run.
        corpus_dir: Corpus directory the documents belong in.
        output_path: Where to write the instructions.
    """
    failed = [o for o in outcomes if o.status == "failed"]
    available = [o for o in outcomes if o.status in {"fetched", "present"}]

    try:
        corpus_display = corpus_dir.relative_to(REPO_ROOT)
    except ValueError:
        corpus_display = corpus_dir

    lines: list[str] = [
        "# Manual source downloads",
        "",
        "_Generated by `scripts/fetch_corpus.py`. Re-run that script to refresh._",
        "",
    ]

    if not failed:
        lines += [
            "**Nothing to do — every source in the manifest was retrieved automatically.**",
            "",
        ]
    else:
        lines += [
            f"`fetch_corpus.py` could not retrieve **{len(failed)} of {len(outcomes)}** "
            "documents. This is expected: CBN and NDPC sites block automated clients, "
            "serve HTML error pages with a 200 status, and move PDFs on redesign. Some "
            "networks also block the `.gov.ng` zone entirely.",
            "",
            "Download each document below in a normal browser and save it to "
            f"`{corpus_display}/` **using the exact filename given**. The filename is how "
            "`manifest.yaml` attaches citation metadata, so it matters.",
            "",
            "After placing the files, rebuild the index:",
            "",
            "```bash",
            f"python scripts/build_index.py --corpus {corpus_display}",
            "```",
            "",
            "---",
            "",
        ]
        for outcome in failed:
            source = outcome.source
            lines += [
                f"## {source.title}",
                "",
                f"- **Save as:** `{corpus_display}/{source.filename}`",
                f"- **Issuer:** {source.issuer}",
                f"- **Effective date:** {source.effective_date or 'unknown'}",
                f"- **Why it matters:** {source.notes or 'part of the core corpus'}",
                "",
                "**Try these URLs first:**",
                "",
            ]
            lines += [f"{i}. <{url}>" for i, url in enumerate(source.urls, start=1)]
            lines += [
                "",
                f"**If those 404, search for:** `{source.search_hint}`",
                "",
            ]
            if source.replaces_sample:
                lines += [
                    f"**Then delete** `{corpus_display}/{source.replaces_sample}` — it is the "
                    "non-authoritative sample summary that this real document replaces.",
                    "",
                ]
            lines += ["<details><summary>What the fetcher tried</summary>", ""]
            lines += [f"- `{attempt}`" for attempt in outcome.attempts] or ["- no attempts logged"]
            lines += ["", "</details>", "", "---", ""]

    if available:
        lines += [
            "## Already in the corpus",
            "",
            *[f"- `{o.source.filename}` — {o.source.title} ({o.status})" for o in available],
            "",
        ]

    lines += [
        "## Swapping in a different corpus entirely",
        "",
        "Nothing about the pipeline is specific to these documents. Point it at any "
        "directory of PDF, Markdown or plain-text files:",
        "",
        "```bash",
        "python scripts/build_index.py --corpus /path/to/your/documents",
        "```",
        "",
        "Add a `manifest.yaml` in that directory to control citation metadata "
        "(`title`, `issuer`, `effective_date`, `source_url`, `authoritative`) per filename.",
        "",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("wrote %s", output_path)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv``.

    Returns:
        0 when at least one document is available, 1 when the corpus is empty.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--corpus",
        type=Path,
        default=REPO_ROOT / "data" / "corpus",
        help="Corpus directory to populate (default: data/corpus)",
    )
    parser.add_argument("--only", action="append", default=[], help="Fetch only these doc_ids")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--list", action="store_true", help="List sources and exit")
    parser.add_argument(
        "--manual-sources",
        type=Path,
        default=REPO_ROOT / "MANUAL_SOURCES.md",
        help="Where to write manual download instructions",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list:
        for source in SOURCES:
            print(f"{source.doc_id:24s} {source.filename:38s} {source.title}")
        return 0

    selected = [s for s in SOURCES if not args.only or s.doc_id in args.only]
    if not selected:
        logger.error("no sources matched --only %s", args.only)
        return 1

    corpus_dir: Path = args.corpus
    corpus_dir.mkdir(parents=True, exist_ok=True)

    outcomes = [fetch_source(s, corpus_dir, args.timeout, args.force) for s in selected]
    update_manifest(corpus_dir, outcomes)
    write_manual_sources(outcomes, corpus_dir, args.manual_sources)

    fetched = sum(1 for o in outcomes if o.status == "fetched")
    present = sum(1 for o in outcomes if o.status == "present")
    failed = sum(1 for o in outcomes if o.status == "failed")

    print()
    print(f"fetched: {fetched}   already present: {present}   failed: {failed}")

    # Any document already in the corpus directory counts, including the sample
    # summaries shipped with the repository.
    existing_docs = [
        p
        for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"} and p.name != "manifest.yaml"
    ]
    if failed:
        print(f"see {args.manual_sources} for what to download by hand")
    print(f"corpus now holds {len(existing_docs)} document(s) in {corpus_dir}")

    if not existing_docs:
        logger.error("corpus is empty; cannot build an index")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
