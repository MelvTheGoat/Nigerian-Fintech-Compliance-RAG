# Deploying to GCP Cloud Run

Exact steps to get this running on a public URL via Docker and Cloud Run.
Total time about 20 minutes, most of it waiting for the first Cloud Build.

Cloud Run scales to zero, so this costs close to nothing at low or no
traffic — you pay per request, not for idle uptime.

---

## Before you start

You need:

- A GCP account with billing enabled (Cloud Run's free tier covers most
  low-traffic demo usage, but a billing account must still be attached).
- The `gcloud` CLI installed and authenticated — <https://cloud.google.com/sdk/docs/install>
- A generation API key from **one** free-tier provider:
  - **Groq** (recommended — fastest, generous free tier) —
    <https://console.groq.com/keys>
  - **Google AI Studio** (Gemini) — <https://aistudio.google.com/app/apikey>
  - Or any OpenAI-compatible endpoint.
- `git`, `docker`, and Python 3.10+ locally.

---

## Step 1 — Build the index locally

**Do this before deploying.** The container loads `index/` at startup and
never builds it. Indexing on boot downloads a model and embeds the whole
corpus, which risks exceeding Cloud Run's startup probe timeout — the
revision will fail to become healthy.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: try to fetch the official regulator PDFs first.
# Anything it cannot reach is written to MANUAL_SOURCES.md with instructions.
python scripts/fetch_corpus.py

python scripts/build_index.py
```

Expected output ends with something like:

index written to /path/to/index
documents 6
chunks 100
embedder onnx:all-MiniLM-L6-v2 (384d)

Confirm the artifacts exist and commit them:

```bash
ls index/
# bm25.json  chunks.jsonl  manifest.json  vectors.npy

git add index/
git commit -m "Build search index"
```

> If `authoritative corpus  False` appears, you are still on the shipped
> sample summaries. That is fine for a demo, but read `MANUAL_SOURCES.md` and
> swap in the real PDFs before anyone relies on it.

---

## Step 2 — Verify it runs locally

```bash
cp .env.example .env
# edit .env: set LLM_PROVIDER=groq and LLM_API_KEY=gsk_...

streamlit run app.py
```

Open <http://localhost:8501>, click an example question, and confirm you get
an answer with an expandable **Sources** panel. If it works locally, it will
work in the container.

Check memory headroom while you are here:

```bash
python scripts/check_memory.py
```

Anything under ~1500 MB peak is comfortable. The default configuration
measures about 225 MB.

---

## Step 3 — Add a Dockerfile

This repo does not ship one, since Streamlit's own free hosting doesn't need
it — Cloud Run does. Create `Dockerfile` in the repo root:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Only what's needed to install deps first, so Docker's layer cache is
# reused on every rebuild that doesn't touch requirements.txt.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run injects $PORT at runtime; Streamlit must bind to it, not 8501.
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

EXPOSE 8080

CMD streamlit run app.py \
    --server.port=${PORT:-8080} \
    --server.address=0.0.0.0
```

And a `.dockerignore` so local artifacts and secrets never enter the image:

.venv/
.env
.git/
pycache/
*.pyc
.cache/
data/feedback.jsonl
data/usage.json

Note what's deliberately **not** ignored: `index/`. The container needs the
prebuilt index baked into the image, same as it needed to be committed to git
for the Hugging Face path — nothing about that constraint changes with the
deployment target.

Build and run it locally once before pushing to GCP, so a broken image is
your problem to fix on your own machine, not a failed Cloud Run revision:

```bash
docker build -t ng-compliance-rag .
docker run -p 8080:8080 --env-file .env ng-compliance-rag
```

Open <http://localhost:8080> and re-run the Step 2 checklist against it.

---

## Step 4 — Create the GCP project and enable services

```bash
gcloud auth login
gcloud projects create ng-compliance-rag --name="NG Compliance RAG"
gcloud config set project ng-compliance-rag

gcloud services enable run.googleapis.com \
    cloudbuild.googleapis.com \
    artifactregistry.googleapis.com
```

If you already have a GCP project you want to deploy into instead, skip the
`projects create` line and `gcloud config set project <your-project-id>`.

---

## Step 5 — Store secrets in Secret Manager

Do **not** bake the LLM API key into the image or pass it as a plain
environment variable in the deploy command — both end up visible in build
logs and image layers.

```bash
gcloud services enable secretmanager.googleapis.com

echo -n "gsk_your_actual_key" | \
  gcloud secrets create llm-api-key --data-file=-
```

To rotate it later:

```bash
echo -n "gsk_new_key" | gcloud secrets versions add llm-api-key --data-file=-
```

---

## Step 6 — Deploy

`gcloud run deploy` builds the image via Cloud Build and deploys it in one
command — no separate `docker push` step required.

```bash
gcloud run deploy ng-compliance-rag \
  --source . \
  --region=europe-west1 \
  --platform=managed \
  --allow-unauthenticated \
  --memory=2Gi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=3 \
  --set-env-vars="LLM_PROVIDER=groq,DAILY_REQUEST_CAP=300,SESSION_REQUESTS_PER_WINDOW=8" \
  --set-secrets="LLM_API_KEY=llm-api-key:latest"
```

Notes on the flags that matter:

- **`--memory=2Gi`** — match this to what `check_memory.py` actually measured
  locally, with headroom. The 2GB free-tier-shaped budget the whole project
  was designed around maps directly onto this number.
- **`--min-instances=0`** — this is what makes it scale to zero and cost
  nearly nothing at low traffic. Set to `1` only if cold starts become an
  actual problem for real users, since that removes the free-idle behavior.
- **`--max-instances=3`** — a cheap safety cap so a traffic spike (or abuse)
  can't scale unboundedly and produce a surprise bill.
- **`--allow-unauthenticated`** — required for a public demo URL. Remove it
  and configure IAM invoker permissions instead if this should be private.

The command prints a `Service URL` on success — that's the public link.

---

## Step 7 — Verify

Open the printed Service URL and work through this checklist:

- [ ] Page loads and shows the title and six example question buttons.
- [ ] The "warming up" notice appears on cold start and then clears.
- [ ] Clicking an example streams an answer token by token.
- [ ] The **Sources** panel expands and shows document, section, page and the
      verbatim retrieved text.
- [ ] The sidebar lists the corpus and the index build date.
- [ ] An out-of-scope question ("what are the data protection rules in
      Kenya?") produces a refusal, not a confident answer.
- [ ] Thumbs up/down registers.
- [ ] No red error box at the top about a missing API key.

A cold start (`min-instances=0`, no recent traffic) takes a few seconds to
tens of seconds depending on how much was evicted — the UI's own "warming up"
message covers this, same as on the free-tier path.

---

## If the deploy fails or the revision won't become healthy

Check logs first:

```bash
gcloud run services logs read ng-compliance-rag --region=europe-west1 --limit=50
```

### "index at ... is missing … Build it first"

`index/` was not present in the build context — check it isn't listed in
`.dockerignore` and that `git status` shows it committed.

```bash
python scripts/build_index.py
git add -f index/
git commit -m "Add index"
gcloud run deploy ng-compliance-rag --source . --region=europe-west1
```

### The build succeeds but the app shows a missing-key warning

`LLM_API_KEY` is not correctly wired through Secret Manager. Confirm the
secret exists and the service account deploying has `Secret Manager Secret
Accessor` on it:

```bash
gcloud secrets versions list llm-api-key
gcloud secrets add-iam-policy-binding llm-api-key \
  --member="serviceAccount:YOUR_PROJECT_NUMBER-compute@developer.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

Retrieval still works in this state — only generation is degraded — which is
why the app warns instead of crashing.

### Revision fails the startup probe / container crashes on boot

Almost always the same three causes as on the free-tier path, since the
memory budget itself did not change:

1. **Something pulled in torch.** Check the image: `docker run --rm
   ng-compliance-rag pip list | grep -i torch`. If `sentence-transformers` or
   `transformers` crept into `requirements.txt`, remove it — the whole point
   of the ONNX embedder is to avoid this dependency.
2. **`ENABLE_RERANKER=1` with `--memory` set too low.** Reranking measures at
   +142 MB with the MiniLM-class cross-encoder. Either bump `--memory` or set
   `ENABLE_RERANKER=0` to confirm this is the cause.
3. **Streamlit not bound to `$PORT`.** Cloud Run injects a random `$PORT`
   (commonly 8080) and healthchecks that exact port — if the Dockerfile's
   `CMD` hardcodes `8501`, the container will look "unhealthy" even though
   Streamlit is running fine internally.

Diagnose memory locally with the same process shape before redeploying:

```bash
python scripts/check_memory.py
```

Reference figures on the shipped configuration: **225 MB** peak, **367 MB**
with reranking enabled.

### `ModuleNotFoundError: No module named 'src'`

`app.py` bootstraps `sys.path` itself, so this means `src/` did not make it
into the image — check `.dockerignore` isn't excluding it and that the
Dockerfile's `COPY . .` runs from the repo root.

### Build fails installing dependencies

Confirm the Dockerfile's Python base image version is new enough for the
pins in `requirements.txt`, and that Cloud Build actually has network access
to PyPI (it does by default; this only bites in VPC-restricted projects).

---

## Costs

Cloud Run's free tier includes a monthly allotment of vCPU-seconds,
memory-GB-seconds, and requests that comfortably covers a low-traffic demo.
Beyond the platform itself, the same two things that mattered on the
free-tier path still apply:

- **LLM API quota.** Bounded by `DAILY_REQUEST_CAP` (300/day) and the
  per-session window (8 per 5 minutes) — these are enforced in application
  code, not by GCP, so they matter regardless of hosting target.
- **Cloud Run request volume and memory allocation.** `--max-instances=3`
  is the actual ceiling on worst-case spend; raise it only once you have a
  reason to expect (and pay for) more concurrent traffic.

---

## Updating a deployed revision

```bash
# after changing the corpus:
python scripts/build_index.py
git add index/ data/corpus/
git commit -m "Refresh corpus and index"

gcloud run deploy ng-compliance-rag --source . --region=europe-west1
```

Each deploy creates a new revision and shifts traffic to it once healthy —
Cloud Run keeps the previous revision available for a fast rollback if the
new one misbehaves:

```bash
gcloud run services update-traffic ng-compliance-rag \
  --to-revisions=PREVIOUS_REVISION_NAME=100 --region=europe-west1
```

Rebuilding the index is still required whenever the corpus or chunking
config changes — the app will happily serve a stale index otherwise, with
the only visible sign being the build date in the sidebar.
