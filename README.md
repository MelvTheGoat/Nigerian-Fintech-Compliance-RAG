# Nigerian Fintech Regulation Assistant

Ask a question about Nigerian fintech rules in plain English. Get a straight
answer — with the exact passage it came from printed right underneath, so you
can check it yourself in about five seconds.

Things like:

- *"What are the KYC requirements for a Tier 1 account?"*
- *"How quickly do we have to report a data breach, and to whom?"*
- *"What's the minimum capital for a Payment Service Bank licence?"*

> ⚠️ **This is not legal advice.** It tells you what the indexed documents say.
> They're a snapshot, regulation changes, and the search can miss things. Check
> the official text before acting on anything here.

> ⚠️ **The documents in this repo are samples, not the real regulation.** See
> [About the documents](#about-the-documents) for what that means and how to
> swap in the official PDFs.

---

## Why I built this

Nigerian fintech compliance rules are scattered. Some live in CBN circulars,
some in the Nigeria Data Protection Act 2023, some in NDPC directives. They're
PDFs on several different websites, they refer to each other constantly, and
they get revised quietly.

So when someone asks a simple question you have two options: read a few hundred
pages, or guess.

Guessing is expensive. Take *"how long do we have to report a breach?"* — that
has **two different answers**. The NDPA gives you one deadline for telling the
Commission. The CBN cybersecurity framework gives you a different one for telling
the Payments System Management Department. If you're a licensed PSP that just had
a breach, both clocks are running.

**Who it's for:** compliance and risk teams at Nigerian fintechs, and the
engineers who have to build whatever the rules require.

---

## What it can and can't do

**It can** find the clauses that relate to your question, answer using only those
clauses, cite each one, show you the full passage behind every claim, and say "I
don't know" when the documents don't cover it.

**It can't** tell you whether *you* are compliant — that needs facts about your
business it doesn't have. It knows nothing outside the documents it has indexed,
and it doesn't replace reading the official text when something matters.

---

## Try it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

That's it — the search index is already built and committed, so there's nothing
to prepare.

It works without an API key: search, citations and the source panel all function,
and only the written summary is degraded (the app says so on screen). For real
answers, add a key — a free [Groq](https://console.groq.com) one is enough:

```bash
cp .env.example .env      # then put your LLM_API_KEY in it
```

Deploying it somewhere is covered in **[DEPLOY.md](DEPLOY.md)**.

**One quirk worth knowing:** on a free hosting tier the app sleeps when idle, so
the first question after a nap takes **30–45 seconds** while the container, index
and embedding model load. The app says so rather than showing a spinner that looks
like a crash. Everything after that comes back in a few seconds.

---

## How it works

Five steps:

1. **You ask a question.** It's checked first — length, obvious prompt-injection
   attempts, and any personal data (BVN, NIN, account numbers), which is stripped
   before anything leaves the machine.
2. **Two searches run at once.** Keyword search is good at exact terms like
   "Tier 1" or "72 hours". Meaning-based search catches passages that say the
   same thing in different words.
3. **The two result lists get merged** into a single ranking.
4. **The best passages go to a language model**, told to answer *only* from those
   passages, cite each one, and refuse if they don't cover the question.
5. **The answer is checked on the way out.** A citation pointing at a source that
   was never retrieved gets stripped, and the claim is flagged as unverified.

<details>
<summary>The same thing as a diagram</summary>

```mermaid
flowchart TB
    subgraph offline["Built ahead of time, then committed"]
        A["data/corpus/<br/>PDF · Markdown · text"] --> B["Extract text"]
        B --> C["Split into passages"]
        C --> D["Meaning index<br/>all-MiniLM-L6-v2"]
        C --> E["Keyword index<br/>BM25"]
        D --> F[("index/")]
        E --> F
    end

    subgraph online["Runs live — 2GB of RAM"]
        G["Your question"] --> H["Safety checks"]
        H --> J["Search both indexes"]
        F -.->|"loaded at startup,<br/>never rebuilt here"| J
        J --> M["Merge the rankings"]
        M -.->|"optional"| N["Re-rank shortlist"]
        M --> O["Build the prompt"]
        N --> O
        O --> P["Language model"]
        P --> Q["Are the citations real?"]
        Q --> R["Answer + sources"]
    end

    style offline fill:#eef6ee,stroke:#5a8f5a
    style online fill:#eef2f8,stroke:#5a7a9f
```
</details>

---

## The choices I'd defend

**No PyTorch.** The meaning-based search uses a small model called
`all-MiniLM-L6-v2`. The usual way to run it pulls in PyTorch, which costs
350–450MB of memory before computing anything. Running the identical model
through `onnxruntime` gives identical results for a fraction of that. On a 2GB
box, this one decision is why everything else fits.

**No vector database.** The passage vectors are a plain array and searching them
is one matrix multiplication — milliseconds at this size, and at a hundred times
this size. A vector database would add a dependency, a build step and an accuracy
trade-off to solve a problem I don't have.

**Merging by rank, not by score.** The two searches produce scores that mean
different things: keyword scores are unbounded, meaning-based scores sit in a
narrow band. Add them and keyword search drowns out the other. So the scores are
thrown away and only the *positions* are combined — the one thing both searches
agree on the meaning of. (Reciprocal Rank Fusion, Cormack et al. 2009.)

**Refusal is a real output, not a hope.** The model emits a specific marker when
the passages don't support an answer, which makes refusal something you can
detect and measure rather than cross your fingers over.

---

## Does it actually work?

Check for yourself — no API key needed:

```bash
python eval/run_eval.py
```

I wrote 60 test questions in `eval/golden_set.yaml`: **50** fair ones with the
correct source sections labelled by hand, and **10** the tool *should* refuse
because the documents don't cover them. Search and answering are scored
separately, because they break for different reasons.

### Finding the right passage

| what it measures | score |
| --- | --- |
| labelled evidence found in the top result | 0.710 |
| labelled evidence found in the top 5 | **0.960** |
| labelled evidence found in the top 10 | 0.980 |
| questions with a right passage in the top 5 | 0.980 |
| questions with a right passage in the top 10 | **1.000** |
| how high the first right passage lands on average (MRR) | **0.842** |

The app sends the top 6 passages to the model, so **0.960 in the top 5 is the
number that matters** — the evidence is almost always in front of the model, and
every single question had a relevant passage somewhere in the top 10.

The first three rows are strict: a question labelled with two relevant sections
only scores half if the search finds one of them. The next two are the gentler
question of whether it found *anything* useful.

### Writing the answer

| what it measures | score |
| --- | --- |
| claims backed by a retrieved passage | 1.000 |
| citations pointing at a real source | 1.000 |
| expected facts and figures that made it in | 0.726 |
| correctly refused the off-topic questions | 0.400 |
| wrongly refused a fair question | 0.060 |

**These need a big caveat.** CI has to run without an API key, so by default the
tests use a *stub* — a stand-in that quotes passages instead of reasoning about
them — and judge output by word overlap rather than meaning.

- The two perfect scores are **nearly tautological**: a stub that can only quote
  what it was handed will always be grounded and cite correctly. They prove the
  plumbing works, not that a model is being faithful.
- **0.726 on facts and figures is a floor, not a ceiling.** Most misses are the
  stub quoting only the first sentences of each passage.
- **0.400 on refusals is the stub's score, not the system's** — see below.

To score the setup you'd actually deploy:

```bash
LLM_API_KEY=... python eval/run_eval.py --provider groq
```

---

## Two things that surprised me

### You can't cheaply tell when a question is off-topic

The obvious optimisation: if the search results look weak, refuse immediately and
skip the model call. I tried it. **It doesn't work**, and the reason is more
interesting than the fix.

How confident the search was on questions it *could* answer versus ones it
*couldn't*:

| | lowest | typical | highest |
| --- | --- | --- | --- |
| fair questions (50) | 0.349 | 0.601 | 0.785 |
| off-topic questions (10) | 0.423 | 0.538 | 0.670 |

They overlap almost completely. *"What are the data protection rules in Kenya?"*
scored **0.670** — more confident than 40 of the 50 legitimate questions. Because
it *is* a question about data protection rules, and the documents are full of
those. The single word that makes it unanswerable barely registers.

Setting a cutoff anyway:

| cutoff | off-topic caught | fair questions wrongly rejected |
| --- | --- | --- |
| 0.50 | 40% | 6% |
| 0.55 | 70% | 20% |
| 0.65 | 90% | **26%** |

Catching 90% of bad questions means turning away one in four good ones. For a
tool whose whole job is answering questions, that's a terrible trade — so
**there's no cutoff in the shipped version**. Refusal is left to the model, which
can tell that Kenya isn't Nigeria. The 0.400 above is what the 0.50 row buys you,
reported as measured rather than quietly tuned away.

### The clever half of the search isn't doing most of the work

I swapped the meaning-based model for a dumb lexical stand-in with no
understanding of language at all:

| meaning-based search | rank quality | top-5 recall |
| --- | --- | --- |
| `all-MiniLM-L6-v2` (real model) | 0.842 | 0.960 |
| hashing stand-in (no model) | 0.820 | 0.900 |

The real model adds about 2 points of rank quality and 6 of recall. Real, but a
*lot* smaller than I expected — keyword search is doing most of the lifting.

In hindsight that makes sense. Regulation is full of distinctive exact terms:
"Tier 1", "72 hours", "N5,000,000" — exactly what keyword search is best at. On a
corpus with more paraphrasing, the gap should widen.

---

## Keeping it inside 2GB

`python scripts/check_memory.py` reproduces the deployed setup in one process and
reports the peak.

| stage | memory |
| --- | --- |
| empty Python | 15.1 MB |
| + Streamlit | 34.7 MB |
| + numpy | 50.5 MB |
| + onnxruntime | 60.2 MB |
| + the search index | 63.0 MB |
| + the embedding model | 214.2 MB |
| + everything wired together | 223.5 MB |
| after answering 3 questions | 225.2 MB |

**Peak: about 225 MB** against a 2048 MB limit. (Repeat runs land between 225 and
236 MB; allocators vary, the conclusion doesn't.)

The embedding model is the whole cost — 90MB of weights on disk becomes ~152MB in
memory, versus around 600MB via the standard PyTorch route. The index barely
matters: roughly 6MB per 4,000 passages, so a corpus forty times larger would
still leave the budget essentially untouched.

**Re-ranking fits after all.** I expected the optional re-ranking model wouldn't:
peak goes from 225 MB to **367 MB**, comfortably inside 2GB. It's still off by
default for an honest but different reason — the weights aren't in this repo, and
a cold start shouldn't quietly download a second model you didn't ask for.

```bash
python scripts/export_reranker.py     # needs optimum/transformers, dev only
ENABLE_RERANKER=1 streamlit run app.py
```

Enable it without exporting first and the app logs a warning and carries on with
normal ranking rather than failing someone's question. **I haven't measured
whether re-ranking makes answers better** — exporting needs network access my
build environment didn't have. The memory number is measured; the quality claim
isn't made.

---

## About the documents

**This repo ships six written summaries, not the real regulation.**

| document | issuer | status |
| --- | --- | --- |
| Nigeria Data Protection Act 2023 | NDPC | ⚠️ sample summary |
| NDPC General Application & Implementation Directive | NDPC | ⚠️ sample summary |
| CBN Three-Tiered KYC Requirements | CBN | ⚠️ sample summary |
| CBN AML/CFT/CPF Regulations | CBN | ⚠️ sample summary |
| CBN Risk-Based Cybersecurity Framework for PSPs | CBN | ⚠️ sample summary |
| CBN Licence Categorisation for Payment Services | CBN | ⚠️ sample summary |

They follow the real section numbering and cover the real substance, but the
wording is paraphrased and **some thresholds are out of date** — the KYC tier
limits in particular are the 2013 figures, since revised.

They exist so the pipeline can be demonstrated end to end, and so the numbers
above are real measurements on a real index rather than hypotheticals. The app
flags them in three places: in the file itself, on every passage in the source
panel, and as a warning on the page.

### Swapping in the real documents

`scripts/fetch_corpus.py` downloads the official PDFs from CBN and NDPC. It
couldn't reach them from my build environment — the `.gov.ng` domains were blocked
by network policy — so it did what it's designed to do: logged each failure and
wrote **[`MANUAL_SOURCES.md`](MANUAL_SOURCES.md)** with the exact URL, filename and
destination for every document.

```bash
python scripts/fetch_corpus.py     # try again from a normal connection
python scripts/build_index.py      # then rebuild
```

Real regulator PDFs are marked authoritative, which removes all the warnings.

Nothing here is specific to Nigerian regulation, either — point it at any folder
of PDF, Markdown or text files:

```bash
python scripts/build_index.py --corpus /path/to/your/documents
```

---

## Settings

Everything is an environment variable; `.env.example` has the full list. The ones
you're likely to touch:

| setting | default | what it does |
| --- | --- | --- |
| `LLM_PROVIDER` | `stub` | `groq`, `gemini`, `openai` or `stub` |
| `LLM_API_KEY` | — | needed for anything except `stub` |
| `RETRIEVAL_TOP_K` | 6 | how many passages the model sees |
| `ENABLE_RERANKER` | 0 | turn on re-ranking |
| `SESSION_REQUESTS_PER_WINDOW` | 8 | per-visitor rate limit |
| `DAILY_REQUEST_CAP` | 300 | total questions per day |
| `MAX_QUESTION_CHARS` | 600 | maximum question length |

---

## Keeping it safe

**On the way in:** questions are length-capped, screened for obvious
prompt-injection attempts, and scrubbed of personal data — BVN, NIN, NUBAN
account numbers, `+234` phone numbers, cards, emails — *before* anything reaches
a third-party API.

**On the way out:** answers can only cite sources that were actually retrieved. An
invented citation is stripped and the statement labelled unverified rather than
silently deleted, so you learn something either way. Answers are scrubbed for
personal data again too.

**Against abuse:** 8 questions per visitor per 5 minutes, 300 per day overall,
plus the length cap. Hitting a limit gets you a friendly message pointing at
self-hosting. The daily counter is written to disk, so a restart doesn't reset it.

Being honest about scope: this app has no tools and no secrets to steal, so prompt
injection is low-severity here. The input filter mostly stops the API quota being
burned by someone turning it into a general-purpose chatbot. It's a heuristic — it
will miss clever attempts and occasionally trip on an innocent question, which is
why a block is a message rather than a ban.

---

## Running the tests

```bash
pytest -q          # 110 tests, no network, no API key needed
ruff check . && ruff format --check .
mypy src eval scripts app.py
```

Tests use a small made-up corpus and the stand-in embedder, so they're fast and
need no network. CI runs lint, type checks and tests on Python 3.10–3.12, checks
the committed index loads, and fails the build if search quality regresses.

---

## What it doesn't do well

1. **The shipped documents aren't authoritative.** Paraphrased summaries with some
   stale thresholds. Replace them before any real use.
2. **The documents are a snapshot.** Regulation changes; the index doesn't until
   someone rebuilds it. `index/manifest.json` records the build date.
3. **Spotting off-topic questions is entirely up to the model.** As measured
   above, no cheap signal from the search side separates on-topic from off-topic.
   A weaker model will refuse less reliably.
4. **Groundedness is judged by word overlap.** A faithful paraphrase sharing few
   words with its source scores badly. It's a conservative floor, not a real
   assessment of meaning.
5. **Re-ranking's benefit is unmeasured.** Memory is measured; answer quality is
   not.
6. **Abbreviations can defeat the search.** One test question asks about a
   "CISO" while the documents spell out "Chief Information Security Officer".
   The real model handles it; the fallback embedder doesn't, and neither search
   bridges that gap on its own.
7. **Personal-data detection is pattern-based.** It reduces exposure; it doesn't
   guarantee it. Don't paste customer records into this thing.
8. **Feedback and usage counters are temporary** on a free tier — they survive a
   restart, not a rebuild. DEPLOY.md covers making them permanent.
9. **Rate limits are per container.** On multiple replicas the daily cap would
   multiply by however many there are.
10. **It still isn't legal advice**, and it still won't tell you whether you're
    compliant.

---

## Licence

MIT.
