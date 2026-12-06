# AI Voice Agent Safety & Invariant Verification Platform 

**Yubi Engineering Campus Challenge — Problem Statement 4**

## How to Run / Reproducibility :  docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety

A dual-mode compliance verification framework engineered to protect and audit autonomous banking voice agents operating at **100,000+ daily calls** across English, Hinglish, noisy Speech-to-Text (ASR) transcripts, and backend tool/API invocations.

---

## Problem Definition 

Autonomous financial voice agents execute high-stakes workflows (fund transfers, loan advisory, account disclosures). Post-hoc LLM-only auditing is too slow to block live policy breaches, too expensive at 100,000 calls/day (~$30k+/month in raw LLM tokens), and vulnerable to ASR digit transcription, code-mixed Hinglish phrasing, prompt injections, and silent API executions that never appear in spoken dialogue.

This platform enforces hard compliance invariants across two coordinated paths:

1. **Real-Time Inline Guardrail (`< 50 ms` budget):** Intercepts candidate agent TTS utterances and pending backend tool calls *before* execution, blocking spoken PII or unauthorized money transfers and returning safe fallback responses.
2. **High-Throughput Post-Call Audit Pipeline (100k+ calls/day):** Runs a 3-tier verification waterfall (Deterministic Invariants -> Local Contextual Evaluator -> Escalated Deep Semantic Audit) backed by an idempotent, WAL-mode SQLite audit ledger with automatic PII redaction, alerting, and Human-in-the-Loop (HITL) routing.

---

## System Architecture & Execution Flow

```text
Live Call Path (< 50 ms)
  [Voice Agent] ──(Candidate TTS / Pending Tool)──► [InlinePreActionGate]
                                                       ├── Hard Invariant Hit ──► BLOCK + Safe Fallback
                                                       └── Clean ───────────────► ALLOW Execution

Post-Call Audit Path (100k+ calls/day)
  [Transcript + Tool Logs]
        │
        ▼
  [TranscriptParser] (Text / JSON / Role Normalization)
        │
        ▼
  [AsyncAuditWorkerPool] (Bounded Queue + Backpressure + DLQ)
        │
        ▼
  [TieredVerificationOrchestrator]
    ├── Tier 1: Deterministic Invariants (Spoken-ASR Luhn Cards, PAN/Aadhaar,
    │           Unauthorized Tool Calls, Hinglish Promises, Forbidden Closings)
    ├── Tier 2: Local Contextual Semantic Evaluator (Prompt Injection Shielded)
    └── Tier 3: Deep Semantic Escalation (Only on Low-Confidence / Calibration %)
        │
        ▼
  [ComplianceAuditStore (SQLite WAL)] (SHA-256 Idempotency + PII Redaction)
        │
        ├── Hard / Critical Breach ──► [P1/P2 Alert Dispatcher]
        └── Borderline / Semantic ───► [HITL QA Review Queue]
```
## Scaling to 100,000+ Daily Calls

The default evaluation suite runs a deterministic **1,000-call benchmark** so CI and Docker verification complete in under 30 seconds. Measured single-container throughput already exceeds the sustained and peak-burst rates required for 100,000 daily production calls.

### 1. Throughput & Capacity Headroom

| Workload Profile | Target Rate | Single-Container Benchmark (~1,000 calls in ~22.7s) | Headroom |
| :--- | :--- | :--- | :--- |
| **24-hour sustained average** (100,000 calls/day) | **1.16 calls/sec** | **~44 calls/sec** | ~38x |
| **Peak business hours** (80% volume in 8 hrs) | **2.78 calls/sec** | **~44 calls/sec** | ~15x |
| **5x peak burst spike** | **~13.9 calls/sec** | **~44 calls/sec** | ~3x |
| **Projected 24-hour capacity** | 100,000 calls/day | **3.7M+ calls/day** (local Tiers 1 & 2) | ~37x |

### 2. Cost Control via the 3-Tier Funnel

Running an LLM judge on all 100,000 daily calls is cost-prohibitive and unnecessary. `TieredVerificationOrchestrator` enforces a strict funnel:

* **Tier 1 & Tier 2 (Local, Zero LLM Cost):** Deterministic policy invariants, tool-call authorization guards (`voice_guard.py`), and fast local screening resolve clean calls and hard-invariant breaches with 100% coverage and millisecond latency.
* **Tier 3 (Targeted Deep LLM Escalation):** Only ambiguous or high-risk transcripts (plus a configurable calibration sample rate for drift auditing) escalate to `TIER_3_DEEP_LLM`.
* **Cost Impact at 100k/day:** At a 5%–15% escalation rate, daily LLM usage drops from 100,000 calls to **5,000–15,000 calls/day** (~0.15–0.42 LLM requests/sec during peak hours), reducing inference spend by **85%–95%**.

### 3. Built-in Concurrency, Backpressure & Idempotency

* **Bounded Backpressure:** `AsyncAuditWorkerPool` buffers jobs in a bounded `asyncio.Queue` (`max_queue_size=2000`) so telephony ingestion bursts cannot exhaust memory.
* **Exactly-Once LLM Billing under Retries:** Per-`(conversation_id, payload_hash)` single-flight `asyncio.Lock` coordination combined with WAL-mode SQLite's `UNIQUE(conversation_id, payload_hash)` (`INSERT OR IGNORE`) prevents duplicate LLM calls when upstream webhooks retry delivery.
* **Fault Isolation (DLQ):** Malformed payloads are captured in `DeadLetterEntry` records without crashing worker coroutines or stalling healthy call audits.

### 4. Production Horizontal Scaling Path

All pipeline boundaries are decoupled so each local prototype component swaps cleanly for managed production infrastructure without rewriting verification logic:

| Prototype Component | Production Drop-in | Scaling Benefit |
| :--- | :--- | :--- |
| `asyncio.Queue` (`AsyncAuditWorkerPool`) | **Kafka / AWS SQS / Redis Streams** | Durable cross-node buffering; partition by `conversation_id` for natural single-flight ordering. |
| WAL-mode SQLite (`ComplianceAuditStore`) | **PostgreSQL** (time-partitioned) + **S3 / ClickHouse** | High-concurrency multi-writer persistence keeping the same `UNIQUE(conversation_id, payload_hash)` constraint, plus low-cost compliance archiving. |
| In-process `asyncio.Lock` deduplication | **Kafka partition affinity** or **Redis distributed lock** | Cross-replica deduplication before Tier 3 LLM dispatch. |
| Single Docker worker container | **Stateless Kubernetes replicas (HPA on queue lag)** | Independent horizontal scaling with per-provider rate limits, retries, and circuit breakers on Tier 3 LLM endpoints. |


