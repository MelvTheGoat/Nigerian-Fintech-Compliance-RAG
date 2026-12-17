"""Work out which published documents a newer one replaces.

Regulators rarely take an old instrument off their website when they issue a
new edition, so both stay listed and both look current. Searching such a
corpus naively surfaces the 2018 cybersecurity framework's six-hour incident
deadline next to the 2024 framework's 24 hours. Two signals link an old
document to its replacement:

1. **Statements.** New instruments usually say what they replace: "This
   framework replaces the Risk-based Cybersecurity Framework and Guidelines
   for Deposit Money Banks and Payment Service Providers issued in 2018", or
   "This Circular supersedes the earlier circular dated February 17, 2025
   (Ref No. ...)". The document named is found by its reference number, or by
   its title (and year, when given) among the same regulator's earlier
   publications, or by its exact date when the subject matches.
2. **Editions.** Two instruments of the same kind from the same regulator
   whose titles are identical once years and words such as "revised" are
   removed are editions of one document, and the newer replaces the older.

Both rules are deliberately conservative: a missed link leaves an old
document ranked as current, which the answer's dated citations still expose,
while a wrong link would hide a document that is in force.

Links are derived from the corpus afresh on every update and never override a
status set by a source's own curation.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

#: Document types that are issued in editions.
INSTRUMENT_TYPES = frozenset(
    {"guideline", "framework", "regulation", "policy", "guidance", "code", "directive"}
)
#: Document types whose text may announce what they replace, and that can
#: be replaced that way.
STATEMENT_TYPES = INSTRUMENT_TYPES | {"circular", "act"}
REPLACEABLE_TYPES = STATEMENT_TYPES | {"exposure_draft"}

#: Title words that carry no identity: connectives, the regulators' own names
#: and edition markers.
_TITLE_STOPWORDS = frozenset(
    """
    a an and as at by for from in into of on or the to with its our this these
    nigeria nigerian cbn ndpc central bank commission
    revised review reviewed updated new final edition version issued issuance
    re circular letter release
    previous earlier said existing current extant all other following
    """.split()
)
#: Titles that are partial changes, not editions of a whole instrument.
_NOT_AN_EDITION = re.compile(
    r"^\s*re\s*:|addendum|amendment|extension|exposure|draft|frequently asked|faq|"
    r"\bpart\s+(?:[ivx]+|\d+)\b|\bphase\b|\baddition(?:al)?\b|\blist of\b|\bschedule\b",
    re.I,
)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_MONTH_NAMES = (
    "january february march april may june july august september october november december"
).split()
_MONTHS = {m: i for i, m in enumerate(_MONTH_NAMES, start=1)}
_MONTH = "(" + "|".join(_MONTH_NAMES) + ")"
_FULL_DATE = re.compile(_MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d\d)", re.I)
_DAY_FIRST_DATE = re.compile(
    r"(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTH + r",?\s+((?:19|20)\d\d)", re.I
)
_MONTH_YEAR = re.compile(_MONTH + r",?\s+((?:19|20)\d\d)", re.I)
#: Regulator reference numbers: BSD/DIR/GEN/LAB/11/023, NDPC/HQ/GN/VOL.03/B/24.
_REFERENCE = re.compile(r"\b[A-Z]{2,6}(?:/[A-Z0-9][A-Z0-9.\-]{0,11}){2,}", re.I)
#: "X supersedes/replaces Y". Passive forms ("superseded by") are excluded:
#: they describe the document itself being replaced, by something else.
_STATEMENT = re.compile(
    r"\b(?:supersedes?|supercedes?|replaces?)\b\s+(?P<object>[^;]{6,320})", re.I
)
_NEGATION = re.compile(r"\b(?:not|nor|never)\b[^.]{0,30}$", re.I)
#: Objects that name part of a document, not a whole one.
_PARTIAL_OBJECT = re.compile(
    r"^(?:the\s+)?(?:provisions?|sections?|paragraphs?|clauses?|requirements?|item)\b", re.I
)
#: Where the name of the replaced document ends.
_TITLE_END = re.compile(
    r"\s(?:issued|dated|dtd|released|published|which|that|with|and\s+all|in\s+(?:19|20)\d\d|"
    r"of\s+" + _MONTH + r"|in\s+" + _MONTH + r")\b|[(,:]",
    re.I,
)

#: Minimum title similarity (token Jaccard) for each rule.
EDITION_SIMILARITY = 0.9
STATEMENT_SIMILARITY = 0.75
SUBJECT_SIMILARITY = 0.5
MIN_TITLE_TOKENS = 3


@dataclass(frozen=True)
class DocRecord:
    """What linking needs to know about one document."""

    id: str
    issuer: str
    title: str
    reference: str
    doc_type: str
    published: date | None
    status: str = "active"


@dataclass(frozen=True)
class Link:
    """``old_id`` is replaced by ``new_id``."""

    old_id: str
    new_id: str
    rule: str  # "statement" or "edition"
    evidence: str


def _singular(word: str) -> str:
    if word.endswith("eaux"):
        return word[:-1]  # bureaux -> bureau
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def title_tokens(title: str) -> frozenset[str]:
    """Identity-bearing words of a title: lower case, singular, no years or stopwords."""
    text = _YEAR.sub(" ", title.lower().replace("&", " and "))
    words = re.findall(r"[a-z0-9]+", text)
    return frozenset(
        _singular(w) for w in words if w not in _TITLE_STOPWORDS and (len(w) > 1 or w.isdigit())
    )


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard similarity of two token sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def normalise_reference(reference: str) -> str:
    """Compare references ignoring case, spaces and trailing punctuation."""
    return re.sub(r"\s+", "", reference).upper().rstrip(".,;)")


def find_statements(text: str) -> list[str]:
    """Objects of "supersedes"/"replaces" statements in ``text``.

    Each returned string starts with the name, reference or date of what is
    replaced. Negated statements ("does not replace or supersede") and
    statements about parts of a document are skipped.
    """
    flat = " ".join(text.split())
    flat = re.sub(r"\b(No|Ref)\.\s", r"\1 ", flat, flags=re.I)
    objects = []
    for match in _STATEMENT.finditer(flat):
        if _NEGATION.search(flat[max(0, match.start() - 40) : match.start()]):
            continue
        obj = re.split(r"\.\s+(?=[A-Z])", match.group("object"), maxsplit=1)[0].strip()
        if _PARTIAL_OBJECT.match(obj):
            continue
        objects.append(obj)
    return objects


def _dates_in(text: str) -> tuple[set[date], set[tuple[int, int]], set[int]]:
    full: set[date] = set()
    for month, day, year in _FULL_DATE.findall(text):
        try:
            full.add(date(int(year), _MONTHS[month.lower()], int(day)))
        except ValueError:
            continue
    for day, month, year in _DAY_FIRST_DATE.findall(text):
        try:
            full.add(date(int(year), _MONTHS[month.lower()], int(day)))
        except ValueError:
            continue
    months = {(int(y), _MONTHS[m.lower()]) for m, y in _MONTH_YEAR.findall(text)}
    years = {int(y) for y in _YEAR.findall(text)}
    return full, months, years


def _named_title(obj: str) -> frozenset[str]:
    head = _TITLE_END.split(obj, maxsplit=1)[0]
    return title_tokens(head)


def _resolve_statement(
    obj: str, newer: DocRecord, earlier: list[DocRecord], by_reference: dict[str, list[DocRecord]]
) -> list[DocRecord]:
    """The earlier documents that ``obj`` names, when they can be told apart."""
    # 1. Reference numbers are unambiguous; one sentence may name several.
    earlier_ids = {d.id for d in earlier}
    named_by_ref = []
    for ref in _REFERENCE.findall(obj):
        hits = [d for d in by_reference.get(normalise_reference(ref), []) if d.id in earlier_ids]
        if hits:
            named_by_ref.append(max(hits, key=lambda d: d.published or date.min))
    if named_by_ref:
        return named_by_ref

    full_dates, months, years = _dates_in(obj)
    named = _named_title(obj)
    newer_tokens = title_tokens(newer.title)

    # 2. A title, narrowed by the year when one is given.
    if len(named) >= MIN_TITLE_TOKENS:
        scored = [(similarity(named, title_tokens(d.title)), d) for d in earlier]
        scored = [(s, d) for s, d in scored if s >= STATEMENT_SIMILARITY]
        if years:
            in_year = [(s, d) for s, d in scored if d.published and d.published.year in years]
            scored = in_year or scored
        if scored:
            best = max(s for s, _ in scored)
            top = [d for s, d in scored if s == best]
            return [max(top, key=lambda d: d.published or date.min)]

    # 3. An exact date (or month) plus a matching subject.
    def same_subject(d: DocRecord) -> bool:
        tokens = title_tokens(d.title)
        return similarity(tokens, newer_tokens) >= SUBJECT_SIMILARITY or (
            len(named) >= 2 and similarity(tokens, named) >= SUBJECT_SIMILARITY
        )

    if full_dates:
        hits = [d for d in earlier if d.published in full_dates and same_subject(d)]
        if len(hits) == 1:
            return hits
    elif months:
        hits = [
            d
            for d in earlier
            if d.published and (d.published.year, d.published.month) in months and same_subject(d)
        ]
        if len(hits) == 1:
            return hits
    return []


def statement_links(documents: Iterable[DocRecord], statements: dict[str, list[str]]) -> list[Link]:
    """Links from "this document replaces ..." statements.

    Args:
        documents: Every indexed document.
        statements: Statement objects (see :func:`find_statements`) by the id
            of the document that makes them.
    """
    docs = [d for d in documents if d.published]
    by_issuer: dict[str, list[DocRecord]] = defaultdict(list)
    by_reference: dict[str, list[DocRecord]] = defaultdict(list)
    for d in docs:
        by_issuer[d.issuer].append(d)
        if d.reference:
            by_reference[normalise_reference(d.reference)].append(d)
    by_id = {d.id: d for d in docs}

    links = []
    for new_id, objects in statements.items():
        newer = by_id.get(new_id)
        if newer is None or newer.doc_type not in STATEMENT_TYPES:
            continue
        assert newer.published is not None
        earlier = [
            d
            for d in by_issuer[newer.issuer]
            if d.id != newer.id
            and d.doc_type in REPLACEABLE_TYPES
            and d.published is not None
            and d.published < newer.published
        ]
        seen: set[str] = set()
        for obj in objects:
            for old in _resolve_statement(obj, newer, earlier, by_reference):
                if old.id not in seen:
                    seen.add(old.id)
                    links.append(Link(old.id, newer.id, "statement", obj[:200]))
    return links


def edition_links(documents: Iterable[DocRecord]) -> list[Link]:
    """Links between editions of one instrument, by title."""
    groups: dict[str, list[tuple[frozenset[str], DocRecord]]] = defaultdict(list)
    for d in documents:
        if (
            d.published is None
            or d.status != "active"
            or d.doc_type not in INSTRUMENT_TYPES
            or _NOT_AN_EDITION.search(d.title)
        ):
            continue
        tokens = title_tokens(d.title)
        if len(tokens) < MIN_TITLE_TOKENS:
            continue
        groups[d.issuer].append((tokens, d))

    links = []
    for members in groups.values():
        for tokens, old in members:
            newer = [
                (t, d)
                for t, d in members
                if d.published and old.published and d.published > old.published
            ]
            matches = [d for t, d in newer if similarity(tokens, t) >= EDITION_SIMILARITY]
            if matches:
                latest = max(matches, key=lambda d: d.published or date.min)
                links.append(Link(old.id, latest.id, "edition", latest.title[:200]))
    return links


def resolve_links(documents: list[DocRecord], statements: dict[str, list[str]]) -> dict[str, Link]:
    """One replacement per document: an explicit statement wins over a title match."""
    result: dict[str, Link] = {}
    for link in edition_links(documents):
        result[link.old_id] = link
    for link in statement_links(documents, statements):
        current = result.get(link.old_id)
        if current is None or current.rule != "statement":
            result[link.old_id] = link
    return result
