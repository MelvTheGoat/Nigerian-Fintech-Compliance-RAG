---
title: Nigerian Fintech Regulation Assistant
emoji: 🏦
colorFrom: green
colorTo: gray
sdk: streamlit
sdk_version: 1.38.0
app_file: app.py
pinned: false
license: mit
short_description: Nigerian fintech regulation Q&A with verifiable citations
---

# Nigerian Fintech Regulation Assistant

A retrieval-augmented question answering system over Nigerian financial-services
and data-protection regulation. Ask a plain question — *"what are the KYC tiers
for a Tier 1 account?"*, *"what does the NDPA require for breach notification?"*
— and get an answer that cites the passage it came from, with the passage shown
next to it so you can check it.

> ⚠️ **This is an information tool, not legal advice.** It reports what the
> indexed documents say. The corpus is a point-in-time snapshot, regulation
> changes, and retrieval can miss. Verify against the official text before
> acting on anything here.

> ⚠️ **The repository ships with a non-authoritative sample corpus.** See
> [Corpus](#corpus) — this matters and is the first thing to fix for real use.

---

## The problem

Nigerian fintech compliance obligations are scattered across CBN circulars,
guidelines and frameworks, the Nigeria Data Protection Act 2023, and NDPC
directives. They are PDFs on several websites, they cross-reference each other,
and they get revised without much fanfare. In practice a compliance officer or
an engineer either reads hundreds of pages to answer one question, or guesses.

Guessing is the expensive option. "How long do we have to report a breach?" has
different answers under the NDPA (to the Commission) and the CBN cybersecurity
framework (to the Payments System Management Department), and both apply to a
licensed PSP that suffers a data breach.

**Who it is for:** compliance officers, risk and legal teams at Nigerian
fintechs, and the engineers who have to build the controls.

**What it does:** finds the relevant clauses, answers from them only, and shows
you the clauses. **What it does not do:** tell you whether *you* are compliant.
That is a judgement call requiring facts the tool does not have.

---

## Architecture

```mermaid
flowchart TB
    subgraph offline["Offline — runs on your machine, output is committed"]
        A["data/corpus/<br/>PDF · Markdown · text"] --> B["Extract<br/>pypdf + section parser"]
        B --> C["Chunk<br/>section-aware, 1200 chars, 180 overlap"]
        C --> D["Embed<br/>all-MiniLM-L6-v2 via onnxruntime"]
        C --> E["BM25<br/>Okapi, k1=1.5, b=0.75"]
        D --> F[("index/<br/>vectors.npy · chunks.jsonl<br/>bm25.json · manifest.json")]
        E --> F
    end

    subgraph online["Online — Hugging Face Space, 2GB RAM"]
        G["Question"] --> H["Input guardrails<br/>length · injection · PII"]
        H --> I["Embed query"]
        F -.->|"loaded once at startup<br/>never built here"| J
        I --> J["Hybrid retrieval"]
        H --> J
        J --> K["Dense<br/>cosine, exact"]
        J --> L["Sparse<br/>BM25"]
        K --> M["Reciprocal Rank Fusion<br/>k=60"]
        L --> M
        M -.->|"optional, flagged"| N["Cross-encoder rerank"]
        M --> O["Prompt<br/>numbered passages + refusal contract"]
        N --> O
        O --> P["LLM provider<br/>Groq · Gemini · OpenAI-compatible"]
        P --> Q["Output guardrails<br/>citation validity · PII scrub"]
        Q --> R["Answer + source panel"]
    end

    style offline fill:#eef6ee,stroke:#5a8f5a
    style online fill:#eef2f8,stroke:#5a7a9f
```

### Design decisions that mattered

**No torch.** Embeddings run `all-MiniLM-L6-v2` through `onnxruntime` rather
than `sentence-transformers`. Same weights, same vectors — importing torch costs
350–450MB of RSS before computing anything, and on a 2GB box that is most of the
budget spent on a dependency used for one 22.7M-parameter forward pass. This one
decision is why everything else fits comfortably.

**Brute-force dense search.** `vectors.npy` is a float32 matrix and search is a
matrix multiply. At 100 chunks (or 10,000) this is milliseconds and needs no
FAISS/hnswlib dependency, no build artifact, and no recall/latency trade-off.

**RRF, not score addition.** BM25 scores are unbounded and grow with query
length and corpus IDF; cosine similarity is bounded and clusters tightly. Adding
them lets BM25 dominate; min-max normalising per query lets one outlier rescale
everything. RRF discards the scores and keeps the ranks — the only thing both
retrievers agree on the meaning of. `k=60` per Cormack et al. (2009).

**Refusal is a named output.** The model is instructed to emit a sentinel token
when the passages do not support an answer. That makes refusal machine-detectable
and therefore measurable, instead of a behaviour we hope for.

---

## Evaluation

Run it yourself — no API key needed:

```bash
python eval/run_eval.py
```

60 questions in `eval/golden_set.yaml`: **50 in-scope** with labelled relevant
sections, **10 out-of-scope** where refusal is the correct answer. Retrieval and
generation are scored separately because they fail for different reasons and are
fixed by different work.

### Retrieval — `all-MiniLM-L6-v2` + BM25 + RRF, 6 documents / 100 passages

| metric | value |
| --- | --- |
| recall@1 | 0.710 |
| recall@3 | 0.850 |
| recall@5 | **0.960** |
| recall@10 | 0.980 |
| hit@1 | 0.760 |
| hit@5 | 0.980 |
| hit@10 | **1.000** |
| MRR | **0.842** |

Recall is measured over *labelled locations*, not "did we find anything": a
question labelled with two relevant sections scores 0.5 when only one is
retrieved. Since the app sends the top 6 passages to the model, recall@5 = 0.960
is the number that matters most — the evidence is almost always in front of the
model. Every labelled question had a relevant passage in the top 10.

### Generation — stub provider, deterministic lexical judge

| metric | value |
| --- | --- |
| groundedness (in-scope) | 1.000 |
| citation validity (in-scope) | 1.000 |
| key-fact recall | 0.726 |
| refusal correctness (out-of-scope) | **0.400** |
| false refusal rate (in-scope) | 0.060 |

**Read these with the caveats, which are large.** CI must run with no API key, so
the default evaluation uses a *stub* provider that quotes retrieved passages
rather than reasoning about them, and a *lexical-overlap* judge rather than an
LLM judge.

- **Groundedness 1.000 and citation validity 1.000 are close to tautological**
  for a stub that can only quote what it was given. They verify the plumbing —
  prompt assembly, marker allocation, the output guardrail — not a model's
  faithfulness. The number to trust here is the guardrail test coverage, not this.
- **Key-fact recall 0.726** means 27% of expected figures and deadlines were
  missing from the answer. Most of this is the stub quoting only the first two
  sentences of each passage. A real model that reads the whole passage should do
  substantially better; this is a floor.
- **Refusal correctness 0.400 is the stub's number, not the system's.** See below.

To evaluate the configuration you actually deploy:

```bash
LLM_API_KEY=... python eval/run_eval.py --provider groq
```

### The interesting negative result: you cannot cheaply detect out-of-scope

The obvious optimisation is a confidence gate — refuse before calling the LLM
when retrieval looks weak. **Measured on this golden set, it does not work.**

Top-1 dense cosine similarity, in-scope vs out-of-scope:

| | min | median | max |
| --- | --- | --- | --- |
| in-scope (50 q) | 0.349 | 0.601 | 0.785 |
| out-of-scope (10 q) | 0.423 | 0.538 | 0.670 |

The distributions overlap almost completely. *"What are the data protection
rules in Kenya?"* scores **0.670** — higher than 40 of the 50 in-scope
questions — because it is a question about data protection rules, and the corpus
is full of those. The one word that makes it unanswerable carries almost no
weight in a 384-dimensional average.

Lexical coverage of question terms separates a little better but not enough. A
threshold sweep:

| threshold | out-of-scope refused | in-scope wrongly refused |
| --- | --- | --- |
| 0.50 | 0.40 | 0.06 |
| 0.55 | 0.70 | 0.20 |
| 0.65 | 0.90 | **0.26** |

Catching 90% of out-of-scope questions costs refusing one in four legitimate
ones. That is a bad trade for a tool whose value is answering questions, so
**there is no scope gate in the shipped system**. Refusal is delegated to the
model, which can tell that Kenya is not Nigeria. The stub's 0.400 is what the
0.50-threshold row above buys, and it is reported rather than tuned away.

### What the dense retriever is actually contributing

Swapping MiniLM for the dependency-free hashing embedder (lexical, no semantics):

| embedder | MRR | recall@5 |
| --- | --- | --- |
| `all-MiniLM-L6-v2` | 0.842 | 0.960 |
| `hashing` (no model) | 0.820 | 0.900 |

On this corpus BM25 does most of the work and the dense side adds ~2 MRR points
and 6 points of recall@5. Regulation is lexically distinctive — people search for
"Tier 1", "72 hours", "N5,000,000" — so this is unsurprising, but it is worth
knowing that the expensive half of the pipeline is not the half doing the work.
On a larger, more paraphrase-heavy corpus the gap should widen.

---

## Memory

`python scripts/check_memory.py` reproduces the deployed process shape —
Streamlit imported, index loaded, embedder loaded, queries served — in one
process, and reports the high-water mark.

| stage | RSS | Δ |
| --- | --- | --- |
| baseline interpreter | 15.1 MB | |
| + streamlit | 34.7 MB | +19.6 |
| + numpy | 50.5 MB | +15.8 |
| + onnxruntime | 60.2 MB | +9.7 |
| + index (100 chunks) | 63.0 MB | +2.9 |
| + all-MiniLM-L6-v2 | 214.2 MB | **+151.2** |
| + retriever & engine | 223.5 MB | +9.3 |
| after serving 3 queries | 225.2 MB | +1.7 |

**Peak RSS: ~225 MB** against a 2048 MB limit and a 1536 MB self-imposed target.
(Successive runs land between 225 and 236 MB — allocator and arena behaviour
varies a little; the conclusion does not.)

- **Embedding model footprint:** 90 MB of fp32 ONNX weights on disk,
  **~152 MB resident** once the runtime's arenas are allocated. For comparison,
  the same model via `sentence-transformers` pulls in torch and lands around
  600 MB.
- **Index size scales at `4 × 384 × n_chunks` bytes** for the dense side —
  about 6 MB per 4,000 chunks. A corpus 40× larger than the shipped one still
  leaves the budget almost untouched.

### Cross-encoder reranking: it fits

The brief anticipated that `ms-marco-MiniLM-L-6-v2` might not fit. **It does.**
Measured marginal cost, by loading a second ONNX session of the same
architecture (ms-marco-MiniLM-L-6-v2 shares the 6-layer/384-hidden MiniLM
backbone with the bi-encoder and differs only in the classification head):

| configuration | peak RSS |
| --- | --- |
| retrieval + generation | 225 MB |
| **+ cross-encoder** | **367 MB** (+142) |

367 MB is comfortably inside 2 GB. Reranking is nonetheless **off by default**,
for a different and honest reason: the repository does not ship the
cross-encoder weights, and a Space should not download a second model on a cold
start unless you have decided you want it. Enable it in two commands:

```bash
python scripts/export_reranker.py     # needs optimum/transformers, dev-only
ENABLE_RERANKER=1 streamlit run app.py
```

If the flag is on but the export is missing, the app logs a warning and serves
the RRF ordering rather than failing a user's question. **I have not measured
whether reranking improves the metrics on this corpus** — the export needs
network access to Hugging Face, which the build environment did not have. The
memory claim is measured; the quality claim is untested and is not made.

---

## Cold start

The free tier sleeps a Space after inactivity. On the first request after a nap
the container starts, imports Streamlit, loads the index and loads the embedder
(downloading its 90 MB of weights if the cache is cold). That is **roughly
30–45 seconds**, and up to ~90 s on a truly cold cache.

The UI states this explicitly rather than showing a spinner that looks like a
hang. Models and index live in `st.cache_resource`, so the cost is paid once per
container, not once per visitor; subsequent questions return in a few seconds,
dominated by the LLM API call, not by retrieval.

---

## Corpus

**The repository ships with six structured summaries, not the real regulation.**
They are clearly marked in-file, flagged per-passage in the sources panel, and
warned about in the sidebar.

| document | issuer | status |
| --- | --- | --- |
| Nigeria Data Protection Act 2023 | NDPC | ⚠️ sample summary |
| NDPC General Application & Implementation Directive | NDPC | ⚠️ sample summary |
| CBN Three-Tiered KYC Requirements | CBN | ⚠️ sample summary |
| CBN AML/CFT/CPF Regulations | CBN | ⚠️ sample summary |
| CBN Risk-Based Cybersecurity Framework for PSPs | CBN | ⚠️ sample summary |
| CBN Licence Categorisation for Payment Services | CBN | ⚠️ sample summary |

They follow the real instruments' section numbering and substance, but the
wording is paraphrased and **thresholds may be out of date** — the KYC tier
limits in particular are the 2013 figures, which have since been revised. They
exist so the pipeline is demonstrable end-to-end and the evaluation numbers are
real numbers on a real index.

`scripts/fetch_corpus.py` retrieves the official PDFs from CBN and NDPC. It
could not reach them from the build environment (the `.gov.ng` zone was blocked
by network policy), so it did what it is designed to do: logged the failures and
wrote **[`MANUAL_SOURCES.md`](MANUAL_SOURCES.md)** with the exact URL, filename
and destination for each document.

```bash
python scripts/fetch_corpus.py          # try again from a normal network
# then, having placed any stragglers by hand:
python scripts/build_index.py
```

Dropping the real PDFs in and rebuilding replaces the samples; `manifest.yaml`
in the corpus directory attaches citation metadata by filename, and real
regulator PDFs are marked `authoritative: true`, which removes the warnings.

### Using a different corpus

Nothing in the pipeline is specific to Nigerian regulation:

```bash
python scripts/build_index.py --corpus /path/to/your/documents
```

PDF, Markdown and plain text are supported. Add a `manifest.yaml` to control
`title`, `issuer`, `effective_date`, `source_url` and `authoritative` per file.
Chunking strategy is swappable too (`--strategy section|fixed`), and new
strategies register in one dict in `src/ingest/chunking.py`.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_index.py        # writes index/ — commit this
cp .env.example .env                 # add your LLM_API_KEY
streamlit run app.py
```

Without an API key the app still runs: retrieval, citations and the source panel
all work, and it says plainly that only the written summary is degraded.

Deployment to Hugging Face Spaces is in **[DEPLOY.md](DEPLOY.md)**. A five-minute
walkthrough, including a deliberate demonstration of a failure mode, is in
**[DEMO_SCRIPT.md](DEMO_SCRIPT.md)**.

### Configuration

Every knob is an environment variable; see `.env.example`. The ones that matter:

| variable | default | purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `stub` | `groq` · `gemini` · `openai` · `stub` |
| `LLM_API_KEY` | — | required for anything but `stub` |
| `RETRIEVAL_TOP_K` | 6 | passages sent to the model |
| `ENABLE_RERANKER` | 0 | cross-encoder reranking |
| `SESSION_REQUESTS_PER_WINDOW` | 8 | per-visitor rate limit |
| `DAILY_REQUEST_CAP` | 300 | global daily budget |
| `MAX_QUESTION_CHARS` | 600 | input length cap |

---

## Guardrails and abuse protection

**Input:** length caps, prompt-injection heuristics (instruction override, system
prompt probing, role reassignment, fake source blocks), and PII redaction tuned
for this domain — BVN, NIN, NUBAN account numbers, `+234` phone numbers, cards,
emails. Identifiers are stripped before the question reaches a third-party API.

**Output:** every answer is checked so that it can only cite markers that were
actually retrieved. An invented `[S9]` is stripped and the answer is annotated
as unverified rather than silently discarded — the user learns something either
way. Answers are PII-scrubbed again on the way out.

**Abuse:** a per-session sliding window (8 requests / 5 minutes), a global daily
cap (300 requests) with a friendly message that explains the limit and points at
self-hosting, and the input length cap that bounds any single request's cost.
The daily counter persists to disk so it survives a container restart within the
same day.

Scope note: this app has no tools and no privileged context to exfiltrate, so
injection is a low-severity problem here. The input guard exists mainly to stop
quota being burned turning it into a general-purpose chatbot, and to keep
personal data out of a third-party API. It is a heuristic filter — it will miss
sophisticated attempts and occasionally fire on an innocent question, which is
why a block is a message rather than a ban.

---

## Testing

```bash
pytest -q          # 104 tests, no network, no API key
ruff check . && ruff format --check .
mypy src eval scripts app.py
```

Tests run against a small synthetic fixture corpus with the hashing embedder, so
they are hermetic and fast. `.github/workflows/ci.yml` runs lint, types, tests on
Python 3.10–3.12, verifies the committed index loads, and gates on retrieval MRR
so a ranking regression fails the build.

---

## Known limitations

1. **The shipped corpus is not authoritative.** Sample summaries, paraphrased,
   with thresholds that may be stale. Replace them before any real use.
2. **The corpus is a snapshot.** Regulation changes; the index does not until it
   is rebuilt. The sidebar shows the build date so a stale index is visible.
3. **Out-of-scope detection depends entirely on the model.** As measured above,
   no cheap retrieval-side signal separates in-scope from out-of-scope on this
   corpus. A weaker generation model will refuse less reliably.
4. **Groundedness is judged lexically.** A faithful paraphrase sharing few words
   with its source scores as ungrounded. The metric is a conservative lower
   bound, not a semantic assessment.
5. **Reranking's quality benefit is unmeasured.** Memory is measured; whether it
   improves ranking on this corpus is not.
6. **Retrieval misses exist.** `cyber-ciso` fails under the hashing embedder
   because the question says "CISO" and the corpus spells out "Chief Information
   Security Officer" — an abbreviation gap neither retriever bridges.
7. **PII detection is regex-based.** It reduces exposure; it does not guarantee
   it. Do not paste customer records into this tool.
8. **Feedback and usage counters are ephemeral** on Spaces free tier — they
   survive restarts, not rebuilds. Attaching a Dataset repo is noted in DEPLOY.md.
9. **Single-container rate limiting.** The daily cap is per container. If a Space
   ever ran multiple replicas, the effective cap would multiply.
10. **This is not legal advice**, and the tool will not tell you whether you are
    compliant.

## Licence

MIT.
