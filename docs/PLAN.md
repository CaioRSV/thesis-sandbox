# Thesis Sandbox — Plan

**Thesis:** *Analysis of LLM Semantic Caching in Distributed Systems* (CIn/UFPE, Computer Science)

This document plans the experimental sandbox: a reproducible environment that simulates
distributed LLM applications backed by dynamic APIs, so that semantic caching strategies can be
implemented, compared and measured.

---

## 1. Research focus

The trade-off being studied is **latency × semantic hit rate × freshness**:

- **RQ1** — How much latency, LLM computation and origin/API traffic does semantic caching save,
  and how does that depend on the similarity threshold and the workload?
- **RQ2** — How often does semantic caching serve **wrong** answers (false semantic hits) and
  **stale** answers (outdated data), and how do these rates depend on the type of data?
- **RQ3** — Which freshness mechanisms (TTL, Age-of-Information-based expiry, conditional
  revalidation, stale-while-revalidate, push invalidation) give the best trade-off for each
  kind of data?
- **RQ4** — How do cache topologies (local, shared, partitioned, replicated) behave once nodes
  are geographically distributed and must keep each other consistent?

Expected outcome: measured efficiency gains, and **guidelines for managing consistency** in
distributed semantic caches, by type of data.

---

## 2. Architecture

```
            ┌───────────────┐
            │ Load generator│  open-loop, seeded, Zipf popularity, paraphrases, hard negatives
            └──────┬────────┘
                   │ HTTP
     ┌─────────────┼──────────────┐        ← tc/netem: WAN latency/jitter/loss between "regions"
┌────▼────┐   ┌────▼────┐   ┌─────▼───┐
│ Gateway │   │ Gateway │   │ Gateway │   N cache nodes (same image, strategy chosen by config)
│ node A  │   │ node B  │   │ node C  │
└──┬───┬──┘   └──┬───┬──┘   └──┬───┬──┘
   │   └─────────┼───┴─────────┘   │      invalidation / sync bus (Redis pub/sub or NATS)
   │        ┌────▼─────┐           │
   │        │ Vector DB│  shared, partitioned, or per-node local index
   │        └──────────┘
┌──▼────────────────────────┐   ┌──────────────────────────────────┐
│ Model backends (OpenAI API)│   │ Domain simulators ("origin APIs") │
│ embeddings: TEI            │◄──│ stocks · e-commerce · news ·      │
│ generation: vLLM | mock    │   │ wiki · delivery · static control  │
└────────────────────────────┘   └──────────────────────────────────┘
   Every request → structured event log (Parquet) + Prometheus/Grafana for live view
```

### Components

| Component | Responsibility |
|---|---|
| **Domain simulators** | Versioned ground-truth data, realistic update processes, API in the domain's own style |
| **Gateway / cache node** | Pluggable lookup, freshness policy and topology; RAG pipeline on miss |
| **Embedding service** | **TEI** (Hugging Face Text Embeddings Inference) — always real, it drives hit/miss decisions |
| **LLM service** | **vLLM** *or* calibrated mock (see §3); Ollama only as fallback |
| **Vector store** | Qdrant or Redis Stack (shared/partitioned); FAISS/hnswlib in-process (local) |
| **Sync bus** | Invalidation and replication messages between nodes |
| **Network emulation** | `tc netem` (or Pumba) between containers to emulate regions |
| **Load generator** | Custom async Python; every request carries ground-truth metadata |
| **Harness** | YAML experiment → compose up → warm-up → load → collect → teardown |

Stack: **Python 3.12, FastAPI, asyncio, httpx**, Docker Compose.

### Model backend layer

The gateway talks to models **only through OpenAI-compatible APIs** (`/v1/chat/completions`,
`/v1/embeddings`), so each backend is a configuration choice, not a code change:

| Role | Main | Alternatives |
|---|---|---|
| Generation | **vLLM** (production-grade serving: PagedAttention, continuous batching, automatic prefix caching) | mock (§3), Ollama (fallback), hosted API |
| Embeddings | **TEI** — dedicated embedding server, the common self-hosted choice | vLLM embedding mode, TEI on CPU, hosted API |

Using production-grade servers makes the measured behaviour (batching, KV-cache limits, prefix
caching) representative of real deployments rather than of a desktop tool.

---

## 3. LLM strategy: real vs. simulated generation

The LLM plays two roles, and only one of them needs a real model:

1. **Deciding reuse** — done by the **embedding model**, which is *always real*. Hit/miss,
   false hits and threshold behaviour all depend on real embeddings.
2. **Producing the answer on a miss** — the experiment only needs its **cost** (latency, tokens)
   and **which data versions it used** (to judge correctness and staleness). The wording does
   not affect any metric.

So generation runs in one of two modes:

- **Real mode** — vLLM with a small quantized model (default `Qwen2.5-3B-Instruct-AWQ`, 4-bit).
- **Mock mode** — an OpenAI-compatible service that builds a deterministic, templated answer from
  the retrieved data and reproduces the *measured* latency of the real server.

Real mode is used for calibration, validation and the key comparisons (long unattended runs
are acceptable: roughly 8–10 real runs per night). Mock mode is used for the full sweeps:
hundreds of runs would take weeks with the real model, and minutes with the mock. Mock mode
also makes correctness checks exact (deterministic answers).

Answer *quality* (hallucination, phrasing) is out of scope and stated as such.

### 3.1 How the mock reproduces vLLM

vLLM does not have fixed slots: it uses **continuous batching** (requests join and leave the
running batch at every decoding step), and the batch is limited by **KV-cache memory**
(PagedAttention blocks). The mock models exactly that:

- **Admission** — a request is admitted when its tokens fit in the remaining KV-cache budget
  (measured from vLLM's startup log); otherwise it waits in a queue.
- **Prefill** — time as a function of the tokens *actually computed*, i.e. after discounting the
  prefix that vLLM's automatic prefix cache already holds (see below).
- **Decode** — per-token time as a function of the current batch size, from a measured table;
  decoding is simulated in small chunks so speed reacts when other requests join or leave.
- **Output length** — sampled per domain from real runs.
- **Noise** — sampled from the real residuals, never invented.

**Prefix caching stays on**, as in production. The mock keeps a model of which prompt prefixes
are cached (shared system prompt, repeated contexts) and charges prefill only for new tokens;
the real server's cached-token counts are used to validate that model. Prefix caching is also
a thesis topic in itself: it is an *exact-prefix, internal* cache below the *semantic,
response-level* cache, so "semantic cache with vs without prefix caching" is an experiment
dimension (§7).

### 3.2 Calibration protocol

- **Grid, not a single point** — embedding load scales with the *request* rate and generation
  load with the *miss* rate, and both change with the cache strategy. Calibration therefore
  covers a grid of **embedding request rate × generation concurrency**, measuring both
  generation and embedding latency in every cell. In mock mode, the mock slows its simulated
  generation according to the current embedding load, and adds the measured contention delay
  to the (real) embedding calls, since the GPU is otherwise idle.
- **Prefix variants** — calibrate with shared and with randomised prefixes, and report the
  difference.
- **Pinned setup** — vLLM/TEI versions, models, quantization, `max-model-len`,
  `gpu-memory-utilization`, driver version and power mode are stored with each profile; a
  profile is only valid for that exact setup.
- **Drift check** — calibrate at the start and end of each session; log GPU clock, temperature
  and power during every run.

### 3.3 Validation criteria (fixed before running the validation)

The same request trace (same seed and arrival times) is run through the real server and the
mock, at low, medium and near-saturation load. P-values are not used as the criterion: with
thousands of samples, a KS test rejects tiny, irrelevant differences. Instead:

1. **Noise floor** — the real system is run twice on the same trace; the KS *D* statistic and
   the Wasserstein distance (in ms) between those two runs define the run-to-run noise.
   Criterion: mock-vs-real distances are **within the real-vs-real noise floor**.
2. **Relevance** — the mock's error must be **< 20 % of the smallest difference between
   strategies** that the thesis claims; otherwise that claim is not backed by the validation.
3. **Tails** — p95 and p99 are compared separately, with **bootstrap confidence intervals**
   (KS and Wasserstein are weak in the tail). TOST equivalence testing on percentiles is an
   option.
4. **Same conclusions** — for key experiments, real and mock mode must **rank the strategies
   the same way** with similar gaps.

These criteria are committed to the repository before the validation runs.

---

## 4. Domains

Domains are chosen so that they **differ along the dimensions that matter for caching**:

| Dimension | Why it matters |
|---|---|
| Volatility | Sets the TTL/AoI trade-off directly |
| Update pattern (Poisson, periodic, bursty, event-driven, state machine) | Decides whether TTL, revalidation or push invalidation wins |
| Data shape (scalar, record, collection, free text) | Payload size, embedding behaviour, partial staleness |
| Query dependency (single entity, comparison, aggregate, time-relative) | One answer may depend on many changing items |
| API style (REST+ETag, paginated search, feed/SSE, GraphQL, authenticated) | Whether cheap revalidation is even possible |
| Entity confusability | Drives false semantic hits |
| Correctness type (exact vs. graded) and scope (global vs. per-user) | What "wrong" and "stale" mean |

### Overview

| # | Domain | Volatility | Shape | API style | Main thing it stresses |
|---|---|---|---|---|---|
| 1 | Stock market | Seconds, bursty, market hours | Numeric | REST + ETag, batch | Extreme staleness, look-alike tickers |
| 2 | E-commerce catalog | Mixed per field | Nested records, collections | Paginated search + detail | Partial staleness, aggregates, product variants |
| 3 | News & live sports | Event-driven, hot-then-frozen | Append-only events + text | Cursor feed + SSE push | Push invalidation, "latest" queries |
| 4 | Documentation / wiki | Rare, batched, wide impact | Long free text (chunked RAG) | GraphQL document API | High reuse, confident-but-stale answers |
| 5 | Delivery tracking | Continuous drift + state machine | Records, geo, ETA | Authenticated REST + webhooks | Graded correctness, predictable changes, per-user data |
| 0 | Static knowledge (control) | Never | Text | None | Upper bound of caching benefit |

Each domain is a plugin implementing the same interface (§5). Entities are synthetic but seeded
with realistic names/values so queries look like real traffic.

### 4.1 Stock market

**Why it's relevant:** the classic "dynamic API behind an LLM" case (finance assistants). It is
the hardest case for freshness: an answer that is correct at 10:00:00 can be wrong at 10:00:05.

**Real-world pattern modelled:**
- ~200 tickers with different liquidity; prices follow a random walk with jumps (GBM + jumps),
  ticks arrive as a Poisson process whose rate varies per stock.
- **Market hours**: busy open/close, quieter mid-day, **frozen after close and on weekends**.
- **Volatility bursts** triggered by news events (cross-domain coupling, §6).

**API:** `GET /quote/{symbol}` with `ETag`/`If-None-Match`, `GET /quotes?symbols=...` (batch),
`GET /movers` (aggregate).

**Query types:** current price, % change today, comparison between two stocks, top movers.

**Quirks:**
- **Market hours make freshness time-dependent**: the same TTL is far too long at the open and
  needlessly short overnight — a direct motivation for AoI-based expiry over fixed TTL.
- **Aggregates** ("top movers") depend on *every* ticker, so almost any tick makes them stale.
- **Hard negatives**: confusable symbols and names (e.g. `AAPL` vs `APLE`, "Meta" vs
  "Meta Materials", share classes like `GOOG` vs `GOOGL`) — embeddings tend to place these close
  together.
- Correctness is reported both strictly (exact version) and with a tolerance (relative price
  error ≤ x %), since a few cents of difference may be acceptable to users.

### 4.2 E-commerce catalog

**Why it's relevant:** shopping assistants are a major LLM use case, and product data mixes
fields with very different lifetimes inside one record.

**Real-world pattern modelled:**
- ~2,000 products in categories with variants (storage, colour, model year).
- **Field-level volatility**: descriptions/specs almost never change; prices change in daily
  repricing jobs plus occasional **flash sales**; stock decreases with every purchase and jumps
  on restock; ratings drift slowly.

**API:** `GET /products?category=&max_price=&sort=&page=` (paginated search),
`GET /products/{id}` (detail, with `ETag`).

**Query types:** specs ("does X have NFC?"), price, availability, comparisons, aggregates
("cheapest 16 GB laptop under R$ 4,000").

**Quirks:**
- **Partial staleness**: one cached answer may combine a spec (always fresh) and a price
  (possibly stale). This motivates tracking dependencies **per field**, not per entity.
- **Search results are hard to revalidate**: a list's version changes when *any* member changes,
  so revalidating an aggregate answer is expensive.
- **Hard negatives**: product variants (`Phone 15` vs `Phone 15 Pro`, 128 GB vs 256 GB) are
  nearly identical in embedding space but have different answers — a very realistic false hit.
- Flash sales cause sudden, correlated change across many products.

### 4.3 News & live sports

**Why it's relevant:** "what's the latest on…" queries are common and *time-relative*: the
question text never changes, but its answer does, even if no single entity is "updated".

**Real-world pattern modelled:**
- Stories follow a lifecycle: **breaking → frequent updates → corrections → frozen**.
- Live matches (local teams, e.g. Sport, Náutico, Santa Cruz) produce bursts of events (goals,
  cards) during a short window, then the result is final forever.

**API:** `GET /feed?since=<cursor>` (append-only, cursor-based), `GET /articles/{id}` (versioned,
with corrections), `GET /stream` (Server-Sent Events push).

**Query types:** latest news on a topic, current score, final result, summary of a story.

**Quirks:**
- **Hot-then-frozen volatility**: an entity is extremely volatile for a while and then never
  changes. Good for adaptive AoI policies; bad for any single fixed TTL.
- **Push is available**, so this is the natural domain for **event-driven invalidation** vs.
  polling/revalidation.
- **Collection dependency**: "latest on X" depends on the *set* of articles, not one record —
  a new article makes it stale without modifying any existing entity.
- **Hard negatives**: similar match-ups ("Sport vs Náutico" vs "Náutico vs Santa Cruz"),
  same topic on different dates.

### 4.4 Documentation / wiki

**Why it's relevant:** internal knowledge-base assistants (support bots, company wikis, product
docs) are the most common production RAG systems and the case where semantic caching pays off
most.

**Real-world pattern modelled:**
- ~500 pages split into chunks; most pages are never edited during a run.
- Edits come in **batches** (release days, policy updates), and one change can affect many
  pages ("refund period changed from 30 to 15 days").

**API:** GraphQL document API — pages/chunks with **revision IDs**, search over chunks.

**Query types:** how-to, policy, troubleshooting, "what's the difference between A and B".

**Quirks:**
- **Highest expected hit rate**: many paraphrases of the same question, and answers stay valid
  for a long time.
- **Rare but wide-impact staleness**: when a policy changes, many cached paraphrased answers
  become wrong at once, and they are *confidently* wrong (nothing in the text looks outdated).
  Invalidation must map **chunk revision → all cached answers that used it**.
- **Large payloads** (long retrieved contexts): bandwidth and prompt size are significant.
- **Hard negatives**: the same procedure for different product versions ("reset password in v2"
  vs "in v3").

### 4.5 Delivery tracking

**Why it's relevant:** logistics and food-delivery assistants ("where's my order?") have very
high query volume, and the domain brings three freshness patterns missing from the others.

**Real-world pattern modelled:**
- Orders move through a **state machine**: placed → picked up → in transit → out for delivery
  → delivered / failed.
- Couriers move on a simplified city graph (e.g. Recife neighbourhoods); location and **ETA drift
  continuously**.
- **Peaks** at lunch and evening; **depot incidents** delay hundreds of orders at once.

**API:** authenticated REST (`GET /orders/{id}`, `GET /users/{id}/orders`, operational
aggregates like `GET /regions/{id}/delays`), plus **webhooks** on state transitions.

**Query types:** where is my order, when will it arrive, has it been delivered, how many orders
are delayed in a neighbourhood (operations view).

**Quirks:**
- **Graded correctness**: an ETA 2 minutes off is fine, 40 minutes off is wrong. Staleness is
  measured as an **error magnitude**, not just yes/no.
- **Predictable changes**: the state machine and ETA tell you *when* the next change is likely
  (an "out for delivery" order changes soon; a "placed" order at night does not). AoI policies
  can **predict** expiry instead of only reacting.
- **Per-user data**: "where is my order?" is the *same text* for every user but has a different
  answer for each. A semantic hit across users is a **data leak**, so the cache must be scoped
  by user — measured as the **cross-user leak rate**. This interacts strongly with distributed
  topologies (partitioning by user/tenant).

### 4.0 Static knowledge (control)

General questions with fixed answers and no API. Nothing ever becomes stale, so this gives the
**upper bound** of caching benefit and isolates the effect of embeddings and threshold alone.

---

## 5. Domain plugin interface

Each domain package provides:

| Part | Responsibility |
|---|---|
| **Entity generator** | Creates entities (seeded; realistic names and values) |
| **Update process** | Time-driven/event-driven changes; every change bumps a version |
| **API adapter** | Exposes data in the domain's API style, with or without `ETag` support |
| **Retriever** | How the gateway fetches context for a query in this domain |
| **Query set** | Templates, paraphrase clusters, hard negatives; paraphrases generated **offline once** with an LLM and **frozen** into dataset files |
| **Ground-truth checker** | Given query, time and versions served → correct / stale (and error size) / wrong entity / cross-user leak |
| **Dependency extractor** | Which entities/fields/versions an answer depends on |

The gateway is domain-agnostic and talks to domains only through this interface.

---

## 6. Cross-domain coupling

Changes in real systems come in correlated bursts, which is exactly when caches fail. The
simulators share an event bus so that:

- a news event about a company triggers a **volatility burst** in its stock;
- e-commerce flash sales/restocks generate **delivery load**;
- a depot incident in delivery appears as a **news item**.

Coupling can be switched off for experiments that need independent domains.

---

## 7. Cache strategies under test

**Lookup:** none (baseline) · exact match · semantic (similarity threshold τ) · semantic +
entity check (extract the entity and require it to match, to reduce false hits).

**Freshness policies:**
- Fixed TTL
- AoI-based adaptive expiry (per domain, per entity volatility, or predicted next change)
- Conditional revalidation (`ETag` / version check against the origin before serving)
- Stale-while-revalidate
- Push invalidation (events/webhooks → invalidate dependent entries)

**Topologies:**
- Local per-node cache
- Centralised shared cache
- Partitioned (sharded vector index; by domain, by entity, or by user)
- Replicated, with invalidations propagated over the sync bus

**Scoping:** global vs per-user cache namespaces (required for delivery).

**Model-side dimensions:**
- **Embedding model** — at least two English models (e.g. `bge-small-en-v1.5` and a stronger
  one such as `bge-base-en-v1.5` or `nomic-embed-text-v1.5`); the model largely decides the
  false-hit rate.
- **vLLM prefix caching** on vs off underneath the semantic cache.
- **Latency profile** — local GPU vs hosted-API-like (mock mode), to generalise beyond one
  laptop.

---

## 8. Metrics

| Dimension | Metric |
|---|---|
| Latency | p50/p95/p99 end-to-end; split into embed / lookup / origin / LLM / network |
| Efficiency | Semantic hit rate; LLM calls and tokens avoided; origin API calls; bytes between nodes |
| Correctness | False-hit rate (wrong entity); cross-user leak rate |
| Freshness | Stale-hit rate; Age of Information at serve time; version lag; graded error (prices, ETA) |
| Cost | Modelled cost per 1k requests (tokens × price + API calls) |

All metrics are reported per domain and for the mixed workload.

---

## 9. Workload

- Query streams from each domain's frozen dataset: paraphrase clusters + hard negatives.
- Zipf popularity over entities; regional locality (different nodes see different mixes).
- Open-loop arrival (Poisson, with daily patterns where relevant) so latency isn't hidden by
  client back-pressure.
- **Single-domain** runs (isolate effects) and a **mixed workload** (all domains sharing one
  cache cluster), including **per-domain vs global** freshness policy comparisons.
- Every run is seeded and repeated (≥ 3) for confidence intervals.

---

## 10. Experiment harness

- Each experiment is a YAML file: topology, number of nodes, τ, freshness policy and parameters,
  domains and mix weights, update-rate overrides, workload, netem profile, LLM mode (real/mock)
  and latency profile, seed, repetitions.
- `harness/run.py experiments/<exp>.yaml` → compose up with parameters → warm-up → load →
  collect event logs → teardown → `results/<exp>/<run>.parquet`.
- **Unattended and resumable** — runs can be queued for hours (e.g. overnight). Each run is
  saved as soon as it finishes; after a crash or reboot the harness skips completed runs and
  resumes. Runs where the GPU state looks abnormal (model reloads, clock drops, errors) are
  flagged, not silently kept.
- `analysis/` turns results into plots (e.g. Pareto fronts of latency vs stale-hit rate,
  hit rate vs τ per domain).

---

## 11. Target environment

- **Host:** Windows + **WSL2**, Docker Desktop (WSL2 backend), Intel i7, **RTX 4050** (likely
  6 GB VRAM).
- **GPU in containers:** recent NVIDIA Windows driver (≥ 580 for CUDA 13 images) + `--gpus all`
  / Compose `deploy` device reservation.
- **Images (pinned):** `vllm/vllm-openai:v0.34.0` (CUDA 13, driver ≥ 580; fallback `v0.11.0` on CUDA 12.8 for driver ≥ 570),
  `ghcr.io/huggingface/text-embeddings-inference:89-1.9.4` (RTX 40 / Ada build).
- **Models:** generation `Qwen/Qwen2.5-3B-Instruct-AWQ` (4-bit, ~2 GB weights); embeddings
  `BAAI/bge-small-en-v1.5`. Queries are in **English**, so English embedding models are used.
- **Estimated VRAM budget (6 GB, to be confirmed by the smoke test):**

  | Item | VRAM |
  |---|---|
  | vLLM model weights (4-bit 3B) | ~2 GB |
  | vLLM KV-cache blocks | ~1.5–2 GB |
  | TEI small model + CUDA overhead | ~0.5–0.8 GB |
  | Windows display | remainder |

- **Fallbacks, in order:** shorter `max-model-len` → `Qwen2.5-1.5B-Instruct-AWQ` → TEI on CPU
  (removes GPU contention, documented as a variant) → Ollama for generation.
- **Long unattended runs:** laptop plugged in, fixed power mode, Windows sleep disabled, Windows
  Update paused during batches, WSL2 memory raised in `.wslconfig`.
- Keep the repository **inside the WSL filesystem** (not `/mnt/c`) for I/O performance.
- **Smoke test** (`scripts/smoke_test.sh`, see `docs/SMOKE_TEST.md`) verifies all of this
  before Milestone 1 builds on it. Still to verify separately: `tc netem` inside Docker
  Desktop's VM (needs `NET_ADMIN` and the `sch_netem` kernel module).

---

## 12. Repository layout

```
thesis-sandbox/
  scripts/          # smoke test and other one-off tools
  services/
    gateway/        # cache node: lookup, freshness, topology, RAG pipeline
    domains/        # simulator host + plugins: stocks, ecommerce, news, wiki, delivery, static
    mock-llm/       # calibrated OpenAI-compatible mock of vLLM
    loadgen/        # workload generator
  cache/            # strategy interfaces and implementations
  datasets/         # frozen query sets per domain
  infra/            # docker-compose base + overlays, netem profiles, monitoring
  experiments/      # YAML experiment configs
  harness/          # runner + collector
  analysis/         # notebooks / plotting
  docs/
```

---

## 13. Milestones

0. **Smoke test** — vLLM + TEI on the target laptop (`docs/SMOKE_TEST.md`); pick the final
   model/memory settings or a fallback from the results.
1. **Skeleton + domain interface** — gateway (no cache), embeddings via TEI + generation via
   vLLM, loadgen, event logging, resumable harness; **stock market** as the first domain.
   Verify netem on WSL2. Baseline numbers.
2. **Semantic cache, single node** — exact vs semantic vs semantic+entity check; τ sweep;
   false-hit measurement. LLM calibration + mock mode.
3. **Remaining domains** — e-commerce, news, wiki, delivery, static control; each validated
   (its checker reports 100 % correct on no-cache runs). Cross-domain coupling.
4. **Freshness policies** — TTL, AoI-adaptive, revalidation, stale-while-revalidate, push
   invalidation; staleness metrics across all domains.
5. **Distribution** — multiple nodes + netem; local vs shared vs partitioned vs replicated;
   per-user scoping.
6. **Full sweeps + analysis** — single-domain, mixed workload, per-domain vs global policies;
   real-LLM validation runs; results and guidelines for the thesis.

---

## 14. Risks and open points

- **Mock fidelity** — mitigated by calibration and real-LLM validation runs (§3).
- **Synthetic data realism** — mitigated by modelling real-world patterns per domain and seeding
  with realistic names; documented as a limitation.
- **Single-host "distribution"** — mitigated by netem; results are about relative behaviour
  across topologies, not absolute WAN numbers.
- **6 GB VRAM** for vLLM + TEI together — checked by the smoke test, with the fallback chain in
  §11.
- **vLLM on WSL2** — vLLM targets Linux; under WSL2 it runs through Docker with GPU access,
  which the smoke test verifies. Ollama remains the generation fallback.
- **Laptop thermal/power limits** — GPU clock and temperature logged in every run; calibration
  repeated at the start and end of each session.
- **WSL2 specifics** (netem) — verified in Milestone 1.
- **Optional 6th domain** (developer platform: repos/issues/CI, relational cascading
  invalidation) — only if time allows.
