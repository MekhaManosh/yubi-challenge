# Problem 4: AI Voice Agent Safety & Invariant Verification

**Candidate:** Mekha Manosh | **Institution & Roll:** VIT-AP University (`23BCE8164`)  
**Repository:** https://github.com/MekhaManosh/yubi-challenge  
**Target Commit:** Submitted via final form (latest CI-verified commit on `main`)

## 1. Problem Definition
Autonomous banking voice agents at 100,000 daily calls risk severe regulatory exposure: spoken PII leaks (cards, PAN, Aadhaar), unauthorized English/Hinglish loan guarantees, and silent fund transfers without identity verification (IDV) or consent. Pure LLM-as-a-Judge auditing fails on latency, cost (~$30k+/month), and determinism. This system enforces hard safety invariants in real time (< 50 ms) while auditing 100% of completed calls with full traceability.

## 2. Solution Approach & Use Case
A dual-path compliance firewall and audit ledger enforces 10 declarative banking policies (`POL-001`–`POL-010`):

1. **Live Pre-Action Guardrails:** Before TTS (`POST /gate/utterance`) or tool execution (`POST /gate/tool`), inline gates verify spoken-ASR credentials, IDV, and consent, returning `allowed: false` plus a safe fallback on violation.
2. **Post-Call Ingestion:** Completed transcripts (text/JSON) and tool-call logs enter `POST /verify` or `POST /audit/batch`.
3. **3-Tier Audit Waterfall:** Deterministic invariants run first, then a local contextual evaluator; Tier 3 LLM review runs only on low-confidence cases or a 5% calibration sample.
4. **Redacted Storage & Ops:** Findings persist to an idempotent ledger with raw PII masked; critical breaches fire `P1` alerts while borderline cases route to a Human-in-the-Loop (HITL) QA queue.

**Trade-off:** Splitting deterministic sub-millisecond blocking from post-call semantic auditing guarantees voice latency bounds without sacrificing nuanced mis-selling detection.

## 3. User Interface Design
FastAPI serves an interactive Swagger UI (`/docs`) allowing compliance teams to test pre-TTS/tool gates, toggle policies live (`PATCH /policies/{id}`), inspect redacted breaches (`/audit/breaches`), track escalation metrics (`/metrics`), and resolve HITL tickets (`/operations/hitl/{id}/resolve`).

## 4. System Architecture & Technical Approach
Verification models a deterministic-first predicate lattice over normalized turns $T = (t_0, \dots, t_n)$ and tool events $E$, pinned to an immutable `PolicyPack` hash $H(P)$.

- **ASR & Hinglish Normalization:** Converts English/Hindi spoken number words to digits and applies Luhn validation to catch spoken card leaks without hardcoded tables.
- **Tiered Orchestrator:** Compiled regex/state-machine rules (Tier 1) verify hard invariants in $O(|T|)$; a local semantic scorer with prompt-injection stripping (Tier 2) resolves contextual cases, avoiding Tier 3 LLM calls on >90% of traffic.
- **Concurrency & Persistence:** Bounded `asyncio.Queue`, multi-worker pool with per-key single-flight locks, DLQ isolation, and WAL-mode SQLite with composite SHA-256 idempotency keys (`conversation_id`, `payload_hash`).

## 5. Invariants, Concurrency & Edge Conditions
- **Sub-50 ms Inline Gate:** Pre-TTS and pre-tool checks execute deterministically with zero blocking I/O.
- **Zero Unmasked PII Persistence:** Sensitive numbers are redacted before ledger writes and alerts.
- **Strict Idempotency:** Per-key `asyncio.Lock` single-flighting plus SQLite unique constraints prevent duplicate records and redundant LLM calls under concurrent retries.
- **Zero Silent Tool Bypass:** Financial tools require verified IDV and consent prior to `turn_index`.

Adversarial tests cover dynamically generated Luhn-valid spoken cards, Hinglish guarantees, prompt injections, malformed payloads, and 100-event duplicate bursts.

## 6. Empirical Benchmarks & Performance Metrics
Executed via `python scripts/run_e2e_eval.py` (Python 3.14.4, Windows 11, 16-core CPU, 8 workers, 0% Tier 3 mock escalation, 1,000 unseen calls + 100 duplicate replays):

- **End-to-End Suite:** 22.68 s (**25/25** tests passed; verified in Docker CI).
- **Inline Gate (500 runs):** 500/500 blocked (250 spoken PII, 250 unauthorized tools); **p50 = 0.048 ms, p95 = 0.082 ms, p99 = 0.123 ms**.
- **24-Scenario Golden Set:** Precision **1.00**, Recall **1.00**, Hard Invariant Recall **1.00**, FPR **0.00**, p95 **0.798 ms**.
- **1,000-Call Stress Test:** 300/300 unseen hard breaches caught (0 FP), 100/100 duplicates skipped, **56.7 calls/sec** (~4.90M/day = **49x** target); per-call **p50 = 0.701 ms, p95 = 0.952 ms, p99 = 1.096 ms**.

## 7. Trade-Off Analysis & Scalability Limits
Single-node WAL SQLite and `asyncio` favor zero-dependency reproducibility over horizontal write scale. Stress-test wall time (17.65 s for 1,000 calls vs. ~0.95 ms compute) shows SQLite fsyncs are the primary bottleneck.

At **10x scale (1M+ calls/day)**, GIL contention and SQLite write locks limit throughput. Production migration swaps `asyncio.Queue` for Kafka partitioned by `conversation_id`, scales stateless Kubernetes workers, replaces SQLite with partitioned PostgreSQL/ClickHouse using batched commits, and serves Tier 3 escalation via async vLLM queues.

## 8. AI Assistance Audit Log
- **Tools Used:** Gemini for architectural scaffolding, boilerplate modules, and test drafting.
- **Defects Diagnosed & Fixed:**
  1. **API Schema Mismatch (`src/main.py`):** AI-generated endpoints accessed non-existent `ingested.conversation_id` and `snapshot.policy_snapshot_hash`, causing 500 errors across `/health`, `/verify`, and `/policies/{id}`. Fixed via deterministic SHA-256 snapshot hashing (`_get_snapshot_hash`) and `conversation_id` propagation.
  2. **Concurrent Duplicate Race (`src/pipeline/worker_pool.py`):** Parallel workers read empty SQLite state before Tier 3 finished, triggering duplicate LLM calls. Fixed via per-key `asyncio.Lock` single-flighting.

## How to Run
```bash
docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety
