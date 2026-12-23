# Nigerian Fintech Compliance Assistant

Ask a question about Nigerian fintech regulation in plain English and get an
answer built only from the official text published by the **Central Bank of
Nigeria (CBN)** and the **Nigeria Data Protection Commission (NDPC)**. Every
statement carries a citation, and every citation opens the passage it came
from, with the document's title, reference number, date and status.

- *"How quickly must a data breach be reported, and to whom?"*
- *"What does a Tier 1 account allow, and what KYC does it need?"*
- *"How long must AML records be kept?"*
- *"What are the cybersecurity obligations for payment service providers?"*

It is built for compliance officers, risk and cybersecurity teams, and the
engineers who have to implement what the rules require.

> **Not legal advice.** The assistant reports what the published documents say.
> It cannot tell you whether *your* organisation is compliant, and the official
> text is always the authority.

---

## What is inside

The corpus is the regulators' own publications, downloaded directly from
`cbn.gov.ng` and `ndpc.gov.ng`. Nothing is paraphrased or summarised by hand.

| Regulator | What is collected |
|---|---|
| **CBN** | Circulars, guidelines, regulations, frameworks, policies, exposure drafts, codes, manuals and press releases from 22 publication feeds, across banking supervision, payments, consumer protection, AML/CFT, financial inclusion, other financial institutions and more |
| **NDPC** | The Nigeria Data Protection Act 2023, the General Application and Implementation Directive (GAID) 2025, the NDPR and its implementation framework, guidance notices, codes of conduct, frameworks, annual reports and news |

Each document keeps the metadata a compliance officer needs: issuer,
type, reference number (e.g. `BSD/DIR/GEN/LAB/…`), issue date, department,
source URL, a SHA-256 of the file, and a **status**: `active`, `superseded`,
`exposure_draft` or `delisted`. Superseded editions and drafts are kept, since
people do ask about them, but search ranks them below the current text and
answers flag them.

Regulators rarely take an old instrument down when they issue a new one, so
the system works out which documents have been replaced. It reads statements
such as *"This framework replaces the Risk-based Cybersecurity Framework …
issued in October 2018"* or *"This Circular supersedes the earlier circular
(Ref No. FPR/DIR/PUB/CIR/001/004)"* and finds the document they name by
reference number, title or date. It also links successive editions of the same
guideline or framework by title. A replaced document is marked `superseded`
with a note naming its replacement, and the document view shows both
directions.

Scanned PDFs are run through OCR, and so are pages whose embedded text layer
is garbled. Running headers, page numbers and table-of-contents leaders are
stripped before passages are indexed.

`python -m src.cli catalog` exports the full list as JSON Lines
([`data/catalog.jsonl`](data/catalog.jsonl)).

---

## How it stays up to date

Regulators publish new circulars every week and occasionally replace a
document in place. The system keeps itself current with no manual step and no
outside service, in up to three independent ways. Use any one of them, or all
three: they share a lock, so they never run at the same time.

1. **Built into the API.** With `SYNC_ENABLED=1` (the default) the API server
   checks both regulators every `SYNC_INTERVAL_HOURS` (default 6) in a
   background thread, and once at start-up if the last update is older than
   that.
2. **A dedicated worker.** `python -m src.cli worker` runs the same schedule
   without serving the API. `docker-compose.yml` runs one next to the API, so
   the API replicas can stay light (`SYNC_ENABLED=0`).
3. **GitHub Actions.** [`.github/workflows/sync.yml`](.github/workflows/sync.yml)
   runs the update every six hours against the production database once the
   repository secret `DATABASE_URL` is set. This keeps the corpus fresh even
   while the server itself is stopped or asleep.

Each update run:

1. **Lists** everything each regulator currently publishes, through the CBN's
   JSON API and the NDPC's WordPress API.
2. **Compares** that list with the database. New publications are queued.
   Known ones are queued again when the listing says they changed, when an
   earlier download failed, or every `SYNC_RECHECK_DAYS` (default 30) to catch
   files replaced in place.
3. **Downloads and extracts** in parallel. A file whose SHA-256 has not changed
   is not processed again.
4. **Links editions**, marking documents that a newer publication replaces.
5. **Embeds** new passages, reusing vectors for passages whose text is
   unchanged.
6. **Publishes** a new corpus version. Every running API process notices
   within `INDEX_REFRESH_SECONDS` (default 60) and swaps in the new index with
   no restart and no downtime.

Every change is recorded (`added`, `updated`, `superseded`, `delisted`,
`relisted`, `fetch_failed`, `processing_failed`) and served by `GET /api/updates` as a
"what's new" feed. A document that disappears from a regulator's listing is
flagged `delisted`, not deleted, because regulators sometimes take down
documents that are still in force. If a run dies mid-way (a crash or a
redeploy), its lock goes stale after `SYNC_STALE_MINUTES` and the next run
picks up where it stopped.

When the extraction code improves, its version number is raised and the next
update re-processes the stored files without downloading them again.

---

### A ready-built library

Building the library from scratch takes hours. So the GitHub Actions updater
also publishes the finished library — every document, passage and vector,
about 125 MB compressed — as the release
[`library`](https://github.com/MelvTheGoat/Nigerian-Fintech-Compliance-RAG/releases/tag/library),
refreshed after every run. It needs no secrets or setup: it starts from the
last published copy and adds what changed. A new server with an empty
database loads it on first boot (`SEED_URL`) and is answering within minutes;
its own updater takes over from there.

The same release holds the library *ready to serve*, with its search index
finished (`library-ready.tar.gz`). A server on a host that stops when idle
loads that on every start instead (`LIBRARY_MODE=published`): it is answering
in about ten seconds, always has the latest published library, and gives the
same results. See [free hosting](DEPLOY.md#free-google-cloud-run). User feedback and server history are
never published.

### When a regulator's website cannot be reached

One website can be down, or refuse requests, while the other works. The site
therefore shows when each regulator was last reached, and says so plainly when
one has not been reached for two days. The NDPC website refuses most requests
from GitHub's servers, so the published library can trail it by a day or more;
a server running its own updater checks the NDPC directly. The GitHub updater
fails, and GitHub emails the owner, when either regulator has not been reached
for a week (`python -m src.cli freshness`).

## How an answer is produced

**Search.** Each question is searched two ways at once: by meaning, with
`BAAI/bge-base-en-v1.5` embeddings, and by keyword, with BM25 using a tokenizer
that keeps references such as `BSD/DIR/2023/12` and amounts such as ₦500,000
intact. The two rankings are fused with reciprocal rank fusion, then a
cross-encoder (`BAAI/bge-reranker-base`) re-scores the top candidates against
the question. Superseded, draft and delisted documents are pushed down, no
single document may fill more than `MAX_CHUNKS_PER_DOCUMENT` slots, and
filters (regulator, document type, category, date range, status) narrow the
search when asked. A question in everyday words ("our customers' data was
leaked") is also searched in the regulators' terms ("personal data breach"),
from the glossary in `src/retrieval/wording.py`.

**Follow-up questions** ("and for Tier 2?") are rewritten into a standalone
question using the conversation so far, so search sees what the user means.

**Writing.** The language model receives today's date and the retrieved
passages, each labelled with its issuer, type, date, reference and status. It
must answer only from those passages, cite each statement as `[S1]`, `[S2]`…,
point out when a source is superseded or a draft, and say plainly when the
documents do not answer the question. A question is declined only when two
models agree that the passages hold no answer.

**Checks on the way in:** a length cap, screening for prompt-injection
attempts, and removal of personal data (BVN, NIN, NUBAN account numbers,
`+234` phone numbers, card numbers, emails) before anything is sent to the
language model.

**Checks on the way out:** a citation that does not match a retrieved passage
is removed and the answer is marked as containing unverified statements.
Personal data is scrubbed again.

**Language models.** Any of: Groq (`openai/gpt-oss-120b` by default), Google
Gemini (`gemini-3.5-flash-lite`), or any OpenAI-compatible endpoint, chosen with
`LLM_PROVIDER`. Each default has stand-in models. One of them is asked as well
when the first has not started within a second, and whichever starts first
writes the answer; they also take over when it is overloaded, over its quota or
withdrawn. With `LLM_BACKUP_API_KEY`, the models of a second company (Groq by
default) stand in as well, for when all of the first one's are out of reach.
An answer that breaks off part-way is written again. Search, sources and the
document library keep working if no language model is available.

---

## Running it

### With Docker (recommended)

Quickest: the published image, one container, SQLite on a volume.

```bash
docker run -d -p 8000:8000 -v library:/app/data \
  -e LLM_PROVIDER=gemini -e LLM_API_KEY=your-key \
  ghcr.io/melvthegoat/nigerian-fintech-compliance-rag:latest
```

It loads the published library on first start, then keeps itself up to date.
The site is at http://localhost:8000.

For production, with PostgreSQL and a separate update worker:

```bash
cp .env.example .env    # set LLM_API_KEY, ADMIN_TOKEN and POSTGRES_PASSWORD
docker compose up -d --build
```

This starts PostgreSQL, the API on port 8000 and the update worker. The worker
loads the published library on first start. Building from scratch instead (`SEED_URL=`) downloads roughly 1 GB
of PDFs and takes a few hours, most of it computing embeddings. The API
starts answering with keyword search once the documents are extracted, and
switches to full search by itself when the embeddings are done. Follow it
with `docker compose logs -f worker`.

### Without Docker

Requires Python 3.12+ and, for scanned documents, Tesseract
(`apt-get install tesseract-ocr` or `brew install tesseract`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # set LLM_API_KEY

python -m src.cli sync            # first build of the corpus
python -m src.cli serve           # API on http://localhost:8000
```

Without `DATABASE_URL` the corpus is a SQLite file in `data/`. With
`DATABASE_URL=postgresql://…` it lives in PostgreSQL, which is what multiple
replicas, the worker and the GitHub Actions updater should share.

### Command line

| Command | What it does |
|---|---|
| `python -m src.cli sync [--source cbn] [--limit N] [--no-embed] [--force]` | Run one update now |
| `python -m src.cli worker` | Run updates on a schedule, without the API |
| `python -m src.cli serve [--port 8000]` | Run the API (and, if enabled, its scheduler) |
| `python -m src.cli stats` | Summarise the corpus and the last updates |
| `python -m src.cli catalog [--output path]` | Export the document list as JSON Lines |
| `python -m src.cli freshness [--max-age-days 7]` | Fail if a regulator was not reached recently |
| `python -m src.cli snapshot [file]` | Write the library to a compressed snapshot |
| `python -m src.cli seed [--from url-or-file]` | Load a snapshot into an empty database |

---

## API

Interactive documentation is served at `/docs` once the API is running.

| Method and path | Purpose |
|---|---|
| `POST /api/ask` | Answer a question with cited sources. Streams with `"stream": true` |
| `POST /api/search` | Search passages without writing an answer |
| `GET /api/documents` | Browse and filter the document library |
| `GET /api/documents/{id}` | One document's metadata, outline, history, and what it replaces or was replaced by |
| `GET /api/documents/{id}/passages` | A document's passages, in order |
| `GET /api/updates` | What changed, newest first |
| `GET /api/sync/status`, `GET /api/sync/runs` | State of the updater |
| `GET /api/meta` | Corpus totals and the available filter values |
| `POST /api/feedback` | Record a thumbs up or down on an answer |
| `GET /api/health`, `GET /api/ready` | Liveness and readiness |
| `POST /api/admin/sync`, `POST /api/admin/reload` | Start an update or reload the index (bearer `ADMIN_TOKEN`) |

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' -d '{
  "question": "How quickly must a payment service provider report a cyber incident?",
  "filters": {"issuers": ["CBN"]}
}'
```

The answer comes back with its sources, each holding the passage text,
document title, reference, date, status, page numbers and the official URL.
Earlier turns go in `history` for follow-up questions.

A streamed answer is a sequence of server-sent events: `sources` as soon as
search finishes, then `delta` events with the text, then `done` with the
checked answer and its citations. A `restart` event means the answer is being
written again: drop the text so far. The same question asked again the same day
is answered from memory.

Questions are rate-limited per client (`RATE_LIMIT_REQUESTS` per
`RATE_LIMIT_WINDOW_SECONDS`) with an overall `DAILY_REQUEST_CAP`, which is
stored in the database and therefore shared by every replica.

The website in `web/` is served by the same process at `/` (set
`WEB_DIST_DIR` to serve another directory, or point it at a missing one to run
the API alone).

---

## Configuration

Every setting is an environment variable, listed with its default and a short
explanation in [`.env.example`](.env.example). The ones that matter most:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` | `stub`, empty, provider default | Language model: `gemini`, `groq` or `openai` |
| `DATABASE_URL` | SQLite in `data/` | Use PostgreSQL in production |
| `SYNC_ENABLED` | `1` | Run the updater inside the API process |
| `SYNC_INTERVAL_HOURS` | `6` | How often to check the regulators |
| `SEED_URL` | the published library | Loaded on first boot when the database is empty |
| `LIBRARY_MODE` | `own` (`published` on Cloud Run) | `published` serves the ready-made library and stores nothing, for hosts that stop when idle |
| `SYNC_RECHECK_DAYS` | `30` | How often to re-download known files to catch silent replacements |
| `ENABLE_RERANKER` | `1` | Cross-encoder re-scoring; off is faster, less precise |
| `ADMIN_TOKEN` | empty | Enables the admin endpoints |
| `CORS_ORIGINS` | `*` | Origins allowed to call the API from a browser |

---

## Measuring quality

[`eval/golden_set.yaml`](eval/golden_set.yaml) holds compliance questions whose
answers were checked by hand against the official documents, plus questions
the assistant must decline because they are outside its scope.

```bash
python -m eval.run_eval                    # search quality: hit@k, MRR, evidence recall
python -m eval.run_eval --generate         # also grade the written answers
python -m eval.run_eval --markdown eval/RESULTS.md --json eval/results.json
```

The latest results are in [`eval/RESULTS.md`](eval/RESULTS.md). On the full
corpus (1,720 documents, 39,111 passages), with the default Gemini model:

- the right document is the first result for 18 of the 20 in-scope questions
  and in the top four for all 20;
- every fact needed was among the passages given to the model, and in the
  written answer, for all 20;
- all 3 out-of-scope questions were declined, no in-scope question was, and
  no answer cited a source that was not there.

That is a small set with known answers: a check that the system works, not a
promise about every question. Read the linked source before acting.

Search took about 5 seconds per question (median, 4 CPUs), most of it the
reranker, and the answer another 3. Lower `RERANK_CANDIDATES` or set
`ENABLE_RERANKER=0` if speed matters more. On a free API key, add
`--per-minute 12` when grading answers.

---

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
ruff check . && ruff format --check .
mypy src eval
```

The tests need no network and no API key: they run the full update pipeline
against a simulated regulator website, with a small offline embedder. GitHub
Actions runs lint, type checks and tests on Python 3.12 and 3.13, and
builds the Docker image.

```
src/
  sources/     CBN and NDPC crawlers: what each regulator publishes
  ingest/      PDF and HTML extraction, OCR, headings, passages
  sync/        the update pipeline, its lock and its scheduler
  db/          SQLAlchemy models (SQLite or PostgreSQL)
  retrieval/   embeddings, BM25, fusion, re-ranking, the live index
  generation/  prompts, language-model providers, answers
  guardrails/  input screening, personal-data removal, citation checks
  api/         the FastAPI service
  cli.py       command-line entry points
eval/          golden questions and the evaluation runner
design/        brand colours and type as design tokens
```

---

## Limitations

1. **It is not legal advice**, and it does not judge whether a particular
   organisation complies.
2. **It only knows what CBN and NDPC publish online.** Acts of the National
   Assembly other than the NDPA, SEC rules, NCC rules and court decisions are
   outside the corpus, and so is anything a regulator never posted.
3. **Some old CBN links are dead.** A number of circulars from the mid-2000s
   are listed on the CBN website but return "not found". They are recorded
   as failed and tried again at each monthly re-check, or as soon as the
   listing changes.
4. **Scanned documents depend on OCR.** Poor scans can still produce
   imperfect text, mostly in tables.
5. **Personal-data removal is pattern-based.** It reduces exposure but cannot
   guarantee it. Do not paste customer records into questions.
6. **The answer is only as good as the language model** chosen. Weaker models
   cite less carefully and decline off-topic questions less reliably;
   `eval/run_eval.py --generate` measures this.

---

## Licence

MIT.
