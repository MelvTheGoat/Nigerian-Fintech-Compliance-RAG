# Deploying

The service is one Docker image with two roles:

- **API** (`python -m src.cli serve`, the image's default command) answers
  questions and serves the document library.
- **Updater** keeps the corpus in step with the CBN and NDPC websites. It runs
  inside the API process (`SYNC_ENABLED=1`), as a separate worker
  (`python -m src.cli worker`), as a one-off job (`python -m src.cli sync`), or
  from GitHub Actions. All of these share a lock in the database, so running
  more than one is safe.

They share one database. Use PostgreSQL for anything beyond a single machine.

To run it for free, start with the next section. Two larger layouts are covered
further down: a single server with Docker Compose, and Google Cloud Run with
its own PostgreSQL.

---

## Free and simplest: Render

[Render](https://render.com) runs a small version of the image on its free
plan (512 MB of memory). It searches the same library. To fit, the language
model puts the search results in order instead of a second model on the
server; [`eval/RESULTS.md`](eval/RESULTS.md) compares the two.

1. On <https://dashboard.render.com>, choose **New → Web Service** and connect
   this repository.
2. Choose the **Free** plan.
3. Under **Advanced**, set **Dockerfile Path** to `./Dockerfile.light` and
   **Health Check Path** to `/api/health`. Leave **Docker Command** empty.
4. Add the environment variable `LLM_API_KEY`, with your Gemini key.
5. Optional: add `LLM_BACKUP_API_KEY`, with a free key from
   <https://console.groq.com/keys>. Groq then answers when Gemini cannot.
6. Deploy.

Render puts every later change to `main` online by itself. (To run the
finished image instead, choose **Existing Image** in step 1 and enter
`ghcr.io/melvthegoat/nigerian-fintech-compliance-rag:light`; new versions then
need **Manual Deploy → Deploy latest reference**.) Either way the library is
always the latest published one: the site loads it when it starts and checks
for a newer one every hour.

A free site sleeps after 15 minutes without visitors, and the next one waits
while it starts: a minute or two. Each question makes two requests to the
language model, one to rank the search results and one to write, and more when
Gemini is slow to respond. A free key allowed the main model 15 requests a
minute and 500 a day when this was written (December 2026); past that, the
stand-in models take over. When none of them can rank within six seconds, the
answer is written from more of the unranked results.

With a Groq key, three of Groq's models are asked after the first two of
Gemini's. They have an allowance of their own, but a small one: in December
2026 the free plan allowed each model 100 requests and 200,000 tokens a day,
and 8,000 tokens a minute. That is two to four questions a minute and roughly
80 a day, so it covers a bad day at Google, not a busy site.

---

## Free: Modal

The full service, with the same models and answers as any other deployment.
[Modal](https://modal.com) stops it when nobody is using it, starts it for the
next visitor, and gives every account free credit each month, enough for a
small site. GitHub puts it online, so there is nothing to install.

1. Sign up at <https://modal.com> with GitHub.
2. In Modal, open **Settings → API Tokens → New Token**. It shows a token ID
   and a token secret.
3. In this repository on GitHub, open **Settings → Secrets and variables →
   Actions** and add three repository secrets: `MODAL_TOKEN_ID`,
   `MODAL_TOKEN_SECRET`, and `LLM_API_KEY` (the Gemini key).
4. Open **Actions → Deploy → Run workflow**. When it finishes, its summary
   shows the site's address, ending in `.modal.run`.

After that, every change on `main` that passes its checks is put online by
itself, and the library is always the latest published one. The first visitor
after a quiet period waits while the site starts. If you add a card to Modal,
set a budget under its billing settings so it can never charge more than you
allow. The settings are in [`deploy/modal_app.py`](deploy/modal_app.py).

---

## Free: Google Cloud Run

The full service, with the same models and answers as any other deployment.
Cloud Run stops it when nobody is using it and starts it for the next visitor,
so it only counts the seconds spent working, and a monthly allowance of those
is [free](https://cloud.google.com/run/pricing): 180,000 vCPU-seconds, 360,000
GiB-seconds and 2 million requests. With the settings below a question uses
about 36 vCPU-seconds, so the allowance covers a few thousand questions a
month.

You need a Google Cloud project with billing turned on, which takes a payment
card; in some countries Google also asks for a deposit first. Open <https://shell.cloud.google.com>, choose the project, and paste:

```bash
read -rsp "Gemini key: " KEY && gcloud run deploy compliance \
  --image ghcr.io/melvthegoat/nigerian-fintech-compliance-rag:latest \
  --region europe-west1 --allow-unauthenticated \
  --cpu 4 --memory 4Gi --execution-environment gen2 \
  --min-instances 0 --max-instances 1 --concurrency 20 --timeout 300 \
  --set-env-vars "LLM_PROVIDER=gemini,LLM_API_KEY=$KEY"
```

It asks for the key without showing it, then prints the site's address.

- **Updates.** The library needs nothing from you: the GitHub Actions updater
  publishes it every six hours, and the server loads the latest on every start
  and looks for a newer one every hour while it runs. To take a new version of
  the *code*, run the command again.
- **Waking up.** The first visitor after a quiet period waits while it starts;
  others do not.
- **Cost.** `--max-instances 1` limits how much can run at once, but Google
  Cloud has no hard spending limit. Set a budget alert of $1 under **Billing →
  Budgets & alerts**. Data sent to visitors is charged beyond a small
  allowance: cents at this size.
- **Ratings** left by visitors are written to the service's log, since nothing
  is stored on the server.

---

## Quickest: one container

Every change on `main` is published as a ready-to-run image. On any machine
with Docker and 4 GB of memory:

```bash
docker run -d --restart unless-stopped -p 8000:8000 -v library:/app/data \
  -e LLM_PROVIDER=gemini -e LLM_API_KEY=your-key -e ADMIN_TOKEN=a-long-secret \
  ghcr.io/melvthegoat/nigerian-fintech-compliance-rag:latest
```

On first start it downloads the published library (about 125 MB) and is
answering within a few minutes; after that it updates itself every six hours.
If `docker pull` asks for a login, make the package public once on GitHub:
the package page, **Package settings → Change visibility → Public**.

---

## The language-model key

`LLM_API_KEY` is the one setting you must supply. For Gemini, create a key at
<https://aistudio.google.com/apikey> and set `LLM_PROVIDER=gemini`; for Groq,
<https://console.groq.com/keys> and `LLM_PROVIDER=groq`. Keep it in the
environment or `.env` (which git ignores), never in the code.

A free key is enough to try the site, but not to run it for the public:

- **Limits.** Free keys allow only a few questions a minute. Beyond that the
  stand-in model answers, and when both are over quota the site says so and
  shows the sources without a written answer.
- **Privacy.** Google may use what is sent on Gemini's free tier to improve
  its products; it does not on the paid tier. Questions to a compliance site
  can be sensitive, so turn on billing before opening it to visitors. Check
  the current terms of whichever provider you choose.

---

## Sizing

| | API | Updater |
|---|---|---|
| CPU | 2 vCPU | 2–4 vCPU (embedding is CPU-bound) |
| Memory | 4 GB with the re-ranker, 2 GB without (`ENABLE_RERANKER=0`) | 3 GB |
| Disk | Models only (baked into the image) | About 1 GB for stored PDFs (`KEEP_RAW_FILES=1`) |

The database holds the text and vectors of every passage: a few hundred MB.

With `SEED_URL` (the default) a new server loads the published library and
skips this. Building from scratch instead downloads about 1 GB of PDFs and embeds roughly 40,000
passages. On 4 vCPU that takes a few hours, most of it computing embeddings.
Later updates take minutes, since only new or changed files are processed.

---

## Option A: one server with Docker Compose

Any Linux VM with Docker works (4 vCPU / 8 GB is comfortable for both roles).

```bash
git clone https://github.com/MelvTheGoat/Nigerian-Fintech-Compliance-RAG.git
cd Nigerian-Fintech-Compliance-RAG
cp .env.example .env
```

In `.env` set at least:

```bash
LLM_PROVIDER=gemini          # or groq, or openai with LLM_BASE_URL
LLM_API_KEY=...
ADMIN_TOKEN=$(openssl rand -hex 32)
POSTGRES_PASSWORD=$(openssl rand -hex 16)
CORS_ORIGINS=https://your-domain.example
```

Then:

```bash
docker compose up -d --build
docker compose logs -f worker      # watch the first build
curl -s localhost:8000/api/ready   # 200 once the first passages are indexed
```

Compose runs three containers: `db` (PostgreSQL 16), `api` (port 8000, with
its own updater turned off) and `worker` (the updater). The API picks up new
documents from the worker by itself within a minute.

Put a reverse proxy with TLS in front of port 8000, for example Caddy:

```
your-domain.example {
    reverse_proxy localhost:8000
}
```

`TRUSTED_PROXIES` is the number of reverse proxies in front of the API: `1`
for a single Caddy or nginx, `0` if the API is exposed directly. Rate limits
then apply per visitor and cannot be dodged by sending a forged
`X-Forwarded-For` header.

**Backups:** `docker compose exec db pg_dump -U compliance compliance | gzip > backup.sql.gz`.
The corpus can always be rebuilt from the regulators' websites; the database
also holds feedback and the change history, which cannot.

**Upgrades:** `git pull && docker compose up -d --build`. New database columns
are added automatically on start. If the extraction code changed, the next
update re-processes stored files on its own.

---

## Option B: Google Cloud Run with its own database

For several servers at once, or to keep ratings and history. For a small site
the [free setup](#free-google-cloud-run) above is simpler.

Cloud Run scales to zero and pauses CPU between requests, so the API's
built-in scheduler cannot be relied on there. Run the API with
`SYNC_ENABLED=0` and update the corpus with a Cloud Run job, GitHub Actions,
or both.

### 1. Database

Create a PostgreSQL 16 database: Cloud SQL, or any hosted PostgreSQL (Neon,
Supabase and others work). Note its connection URL:

```
postgresql://USER:PASSWORD@HOST:5432/DBNAME
```

### 2. Project, image and secrets

```bash
export PROJECT_ID=your-project REGION=europe-west1
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com secretmanager.googleapis.com cloudscheduler.googleapis.com

gcloud artifacts repositories create compliance --repository-format=docker --location=$REGION
export IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/compliance/api:latest
gcloud builds submit --tag $IMAGE

printf '%s' 'postgresql://...' | gcloud secrets create database-url --data-file=-
printf '%s' 'your-llm-key'     | gcloud secrets create llm-api-key  --data-file=-
openssl rand -hex 32 | tr -d '\n' | gcloud secrets create admin-token --data-file=-
```

Grant the Cloud Run service account the *Secret Manager Secret Accessor* role
on the three secrets.

### 3. The API

```bash
gcloud run deploy compliance-api \
  --image $IMAGE --region $REGION --allow-unauthenticated \
  --cpu 2 --memory 4Gi --concurrency 20 --timeout 300 \
  --min-instances 0 --max-instances 4 \
  --set-env-vars LLM_PROVIDER=gemini,SYNC_ENABLED=0,CORS_ORIGINS=https://your-domain.example \
  --set-secrets DATABASE_URL=database-url:latest,LLM_API_KEY=llm-api-key:latest,ADMIN_TOKEN=admin-token:latest
```

With `--min-instances 0` the first request after an idle period waits while a
container starts and loads the index (about 20–40 seconds). Set
`--min-instances 1` to avoid that.

Streaming answers work on Cloud Run as long as the request timeout is longer
than the slowest answer; 300 seconds is ample.

Cloud Run's front end appends the caller's address to `X-Forwarded-For`, so
the default `TRUSTED_PROXIES=1` is right. Behind an external HTTPS load
balancer, which appends its own address as well, set `TRUSTED_PROXIES=2`.

### 4. The updater as a scheduled job

```bash
gcloud run jobs create compliance-sync \
  --image $IMAGE --region $REGION \
  --cpu 4 --memory 4Gi --task-timeout 6h --max-retries 1 \
  --set-env-vars KEEP_RAW_FILES=0 \
  --set-secrets DATABASE_URL=database-url:latest \
  --command python --args=-m,src.cli,sync,--trigger,cloud-run-job

gcloud run jobs execute compliance-sync --region $REGION   # first build now

gcloud scheduler jobs create http compliance-sync-every-6h \
  --location $REGION --schedule "17 */6 * * *" \
  --uri "https://run.googleapis.com/v2/projects/$PROJECT_ID/locations/$REGION/jobs/compliance-sync:run" \
  --http-method POST \
  --oauth-service-account-email PROJECT_NUMBER-compute@developer.gserviceaccount.com
```

`KEEP_RAW_FILES=0` because a job's disk does not persist. The cost is that an
extraction upgrade downloads files again instead of reading stored copies.

---

## Updating from GitHub Actions

`.github/workflows/sync.yml` runs an update every six hours with no setup:
it loads the last published library, fetches what changed on the CBN and
NDPC websites, and publishes the result to the release `library`, which new
servers load on first boot. It can also be started by hand from the Actions
tab, optionally for one regulator.

To also update a production PostgreSQL directly, add a repository secret
**`DATABASE_URL`** (Settings → Secrets and variables → Actions); it must
accept connections from the internet.

A job stops after four and a half hours and publishes what it has. The very
first build may need two runs; the second continues where the first stopped,
because finished documents are not processed again and only passages without
vectors are embedded.

---

## Operating it

| Task | How |
|---|---|
| Is it up? | `GET /api/health` (process alive), `GET /api/ready` (index loaded) |
| When did the corpus last update? | `GET /api/sync/status` |
| What changed recently? | `GET /api/updates` |
| Start an update now | `curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" https://…/api/admin/sync` |
| Reload the search index now | `curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" https://…/api/admin/reload` |
| Corpus summary | `python -m src.cli stats` (with the production `DATABASE_URL`) |

**Changing the embedding model:** set `EMBEDDING_MODEL` on the API and the
updater together. The next update re-embeds every passage with the new
model; until it finishes, search falls back to keyword ranking for passages
that do not yet have a vector from the new model.

**Changing the language model:** set `LLM_PROVIDER`, `LLM_MODEL` and
`LLM_API_KEY`, then restart the API. `LLM_BACKUP_PROVIDER`,
`LLM_BACKUP_MODEL` and `LLM_BACKUP_API_KEY` do the same for the backup. On Gemini, `LLM_MODEL=gemini-4-hydrogen`
writes fuller answers than the default, at about five times the price and
twice the wait. Run `python -m eval.run_eval --generate`
against the new model before switching production over.

---

## Troubleshooting

**`/api/ready` stays at 503.** The corpus is empty or still on its first
build. Check the updater's logs, or `GET /api/sync/status`.

**The site says written answers are switched off.** The server was started
without `LLM_API_KEY`. Add it to the environment and restart.

**The site says the daily limit for written answers has been reached.** The
free allowance of every model is used up. Google resets it at midnight Pacific
time, 8 or 9 in the morning in Nigeria. `/api/meta` lists the models and how
long each is being left alone. For a higher limit, turn on billing for the
key's project in Google AI Studio, or add a backup with `LLM_BACKUP_API_KEY`.

**Answers say the language model is unavailable.** `LLM_API_KEY` is
wrong, the provider is rate-limiting, or it has withdrawn the model. Search
and sources still work. The API logs say which; for a withdrawn model, set
`LLM_MODEL` to a current one.

**Answers end with "it reached the length limit".** Raise `LLM_MAX_TOKENS`.

**An update reports "another update is running".** Another updater holds the
lock. If that process died, its lock expires after `SYNC_STALE_MINUTES`
(default 10) and the next run continues.

**Many `fetch_failed` events for old CBN circulars.** Some links on the CBN
website are dead (HTTP 404). They are recorded once and tried again at the
monthly re-check.

**Out of memory on the API.** Turn off the re-ranker (`ENABLE_RERANKER=0`),
or give the container 4 GB.
