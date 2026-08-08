# Deploying to Hugging Face Spaces

Exact steps to get this running on a public URL. Total time about 15 minutes,
most of it waiting for the first build.

Everything here uses the free tier: **2 vCPU, 2 GB RAM, 16 GB disk, CPU only**,
and the Space sleeps after ~48 hours of inactivity.

---

## Before you start

You need:

- A Hugging Face account — <https://huggingface.co/join>
- A generation API key from **one** free-tier provider:
  - **Groq** (recommended — fastest, generous free tier) —
    <https://console.groq.com/keys>
  - **Google AI Studio** (Gemini) — <https://aistudio.google.com/app/apikey>
  - Or any OpenAI-compatible endpoint.
- `git` and Python 3.10+ locally.

---

## Step 1 — Build the index locally

**Do this before deploying.** The Space loads `index/` at startup and never
builds it. Indexing on boot downloads a model and embeds the whole corpus, which
exceeds the platform's startup timeout — the Space will fail to start.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: try to fetch the official regulator PDFs first.
# Anything it cannot reach is written to MANUAL_SOURCES.md with instructions.
python scripts/fetch_corpus.py

python scripts/build_index.py
```

Expected output ends with something like:

```
index written to      /path/to/index
documents             6
chunks                100
embedder              onnx:all-MiniLM-L6-v2 (384d)
```

Confirm the artifacts exist and commit them:

```bash
ls index/
# bm25.json  chunks.jsonl  manifest.json  vectors.npy

git add index/
git commit -m "Build search index"
```

> If `authoritative corpus  False` appears, you are still on the shipped sample
> summaries. That is fine for a demo, but read `MANUAL_SOURCES.md` and swap in
> the real PDFs before anyone relies on it.

---

## Step 2 — Verify it runs locally

```bash
cp .env.example .env
# edit .env: set LLM_PROVIDER=groq and LLM_API_KEY=gsk_...

streamlit run app.py
```

Open <http://localhost:8501>, click an example question, and confirm you get an
answer with an expandable **Sources** panel. If that works locally it will work
on the Space.

Check the memory headroom while you are here:

```bash
python scripts/check_memory.py
```

Anything under ~1500 MB peak is comfortable. The default configuration measures
about 225 MB.

---

## Step 3 — Create the Space

1. Go to <https://huggingface.co/new-space>.
2. **Owner**: your username. **Space name**: e.g. `ng-compliance-rag`.
3. **License**: MIT.
4. **SDK**: **Streamlit**.
5. **Space hardware**: **CPU basic — 2 vCPU, 16 GB** (the free option).
6. **Visibility**: Public.
7. Click **Create Space**.

You now have an empty Space repo at
`https://huggingface.co/spaces/<username>/ng-compliance-rag`.

The Streamlit SDK, version and entrypoint are already declared in the YAML
frontmatter at the top of `README.md`, so there is nothing else to configure:

```yaml
sdk: streamlit
sdk_version: 1.38.0
app_file: app.py
```

---

## Step 4 — Push the code

Hugging Face Spaces are git repos. Add the Space as a second remote alongside
GitHub:

```bash
git remote add space https://huggingface.co/spaces/<username>/ng-compliance-rag
git push space main
```

If your local branch is not `main`:

```bash
git push space HEAD:main
```

Authentication: use a **write** access token from
<https://huggingface.co/settings/tokens> as the password when prompted (your
account password will not work). To avoid repeated prompts:

```bash
pip install huggingface_hub
huggingface-cli login
```

The build starts automatically. Watch it under the Space's **Logs** tab.

---

## Step 5 — Set the secrets

In the Space: **Settings → Variables and secrets → New secret**.

| name | value | required |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | yes |
| `LLM_API_KEY` | your key | yes |
| `LLM_MODEL` | e.g. `llama-3.3-70b-versatile` | no |
| `DAILY_REQUEST_CAP` | e.g. `300` | no |
| `SESSION_REQUESTS_PER_WINDOW` | e.g. `8` | no |

Use **Secrets** (encrypted) for the API key, not **Variables** (public).

The Space restarts on secret changes. `.env` is gitignored and is never
deployed — it is for local development only.

---

## Step 6 — Verify

Open `https://huggingface.co/spaces/<username>/ng-compliance-rag`.

Work through this checklist:

- [ ] Page loads and shows the title and six example question buttons.
- [ ] The "warming up" notice appears on first load and then clears.
- [ ] Clicking an example streams an answer token by token.
- [ ] The **Sources** panel expands and shows document, section, page and the
      verbatim retrieved text.
- [ ] The sidebar lists the corpus and the index build date.
- [ ] An out-of-scope question ("what are the data protection rules in Kenya?")
      produces a refusal, not a confident answer.
- [ ] Thumbs up/down registers.
- [ ] No red error box at the top about a missing API key.

First load after a sleep takes 30–90 seconds. That is the platform, not a bug —
the UI says so explicitly.

---

## If the Space fails to start

Open the **Logs** tab first; the failure is almost always one of these.

### "index at /home/user/app/index is missing … Build it first"

`index/` was not committed. `.gitignore` deliberately does **not** ignore it.

```bash
python scripts/build_index.py
git add -f index/
git commit -m "Add index"
git push space HEAD:main
```

### The build succeeds but the app shows a missing-key warning

`LLM_API_KEY` is unset or is a Variable rather than a Secret. Retrieval still
works in this state — only generation is degraded — which is why the app warns
instead of crashing.

### Killed during startup / "Memory limit exceeded" / restart loop

The container exceeded 2 GB. In order of likelihood:

1. **Something pulled in torch.** `pip list | grep -i torch` on the Space. The
   whole point of the ONNX embedder is to avoid this; if `sentence-transformers`
   or `transformers` crept into `requirements.txt`, remove it.
2. **`ENABLE_RERANKER=1` plus a large export.** Reranking measures at +142 MB
   with the MiniLM-class cross-encoder, which fits — but a larger cross-encoder
   will not. Set `ENABLE_RERANKER=0` to confirm.
3. **A much larger corpus.** Dense vectors cost `4 × 384 × n_chunks` bytes
   (~6 MB per 4,000 chunks), so this is rarely the cause on its own, but
   `chunks.jsonl` is held in memory too.

Diagnose locally with the same process shape:

```bash
python scripts/check_memory.py
```

Reference figures on the shipped configuration: **225 MB** peak, **367 MB** with
reranking enabled, against a **2048 MB** hard limit.

### Startup timeout

The app is trying to do work at boot that belongs offline. It should only *load*
`index/`. Confirm you are not running `build_index.py` from `app.py`.

Note that the embedding model (~90 MB) downloads on first startup if it is not
cached; that is normal and happens once per container.

### `ModuleNotFoundError: No module named 'src'`

`app.py` bootstraps `sys.path` itself, so this means the repo layout did not
survive the push. Confirm `src/` is present in the Space's **Files** tab.

### Build fails installing dependencies

Check `sdk_version` in the README frontmatter matches a Streamlit version that
exists, and that `requirements.txt` pins are installable on Python 3.10+.

---

## Optional: persist feedback across rebuilds

The container filesystem is ephemeral. `data/feedback.jsonl` survives restarts
but not rebuilds. To keep it, create a private Dataset repo and push the log
periodically from the app using `huggingface_hub` and an `HF_TOKEN` secret. This
adds a dependency and is deliberately not enabled by default.

---

## Updating a deployed Space

```bash
# after changing the corpus:
python scripts/build_index.py
git add index/ data/corpus/
git commit -m "Refresh corpus and index"
git push space HEAD:main
```

The Space rebuilds automatically. Rebuilding the index is required whenever the
corpus or the chunking configuration changes — the app will happily serve a
stale index otherwise, and the only visible sign is the build date in the sidebar.

---

## Costs

Everything above is free tier. The things that can actually cost money or break:

- **LLM API quota.** Bounded by `DAILY_REQUEST_CAP` (300/day) and the
  per-session window (8 per 5 minutes). Lower them if your provider's free tier
  is tighter than you expect.
- **Space uptime.** Free CPU Spaces sleep when idle and wake on request. There
  is no charge, only the cold start.
