Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Mekha Manosh
Institution & Roll Identifier: VIT - AP University | 23BCE8164
GitHub Repository Link: [(https://github.com/MekhaManosh/yubi-challenge-voice-safety)]
Target Commit Hash: [See final submitted SHA / Exact 40-char SHA]

## 1. Problem Definition
Autonomous banking voice agents operating at 100,000 daily calls create severe regulatory and financial exposure: spoken PII leakage (card numbers, PAN, Aadhaar), unauthorized loan guarantees in English or Hinglish, and silent backend fund transfers executed without identity verification (IDV) or customer consent. Pure LLM-as-a-Judge auditing fails on latency, cost (~$30k+/month at scale), and determinism. The objective is a production-grade verification system guaranteeing hard safety invariants in real time (< 50 ms) while auditing every completed call reliably with full traceability.

## 2. Solution Approach with Use Case
The platform operates as a dual-path compliance firewall and audit ledger across 10 declarative banking policies (`POL-001` to `POL-010`):

1. **Live Pre-Action Guardrails:** Before the voice agent speaks (`POST /gate/utterance`) or triggers an API (`POST /gate/tool`), the inline gate verifies spoken-ASR credentials, IDV prerequisites, and explicit consent, returning `allowed: false` plus a safe fallback utterance when violated.
2. **Post-Call Ingestion:** Completed transcripts (raw text or JSON) and backend tool-call arrays enter `POST /verify` or `POST /audit/batch`.
3. **3-Tier Audit Waterfall:** Deterministic invariants run first, followed by a local contextual evaluator; expensive deep semantic evaluation triggers only on low-confidence findings or a configurable calibration sample (default 5%).
4. **Redacted Storage & Ops Routing:** Findings persist to an idempotent audit ledger with raw PII masked; critical breaches fire `P1` alerts while borderline semantic findings route to a Human-in-the-Loop (HITL) QA queue.

**Trade-off rationale:** Splitting real-time blocking (deterministic-only, sub-millisecond) from post-call semantic auditing guarantees strict voice latency bounds without sacrificing nuanced tone/mis-selling detection.

## 3. User Interface Design
FastAPI serves an interactive OpenAPI/Swagger console (`/docs`) enabling compliance analysts and engineers to test pre-TTS/tool gates, toggle policies live (`PATCH /policies/{id}`), inspect redacted breaches (`/audit/breaches`), monitor throughput/escalation metrics (`/metrics`), and resolve HITL tickets (`/operations/hitl/{id}/resolve`).

## 4. System Architecture & Technical Approach
Compliance verification is modeled as a deterministic-first predicate lattice over normalized turn sequences $T = (t_0, \dots, t_n)$ and tool events $E$, governed by an immutable `PolicyPack` snapshot hash $H(P)$.

* **ASR & Hinglish Normalization:** Converts spoken English/Hindi number words into digit streams and runs mathematical Luhn validation, catching spoken card leaks without hardcoded lookup tables.
* **Tiered Orchestrator:** Compiled regex/state-machine predicates (Tier 1) handle zero-tolerance invariants in $O(|T|)$; a lightweight local semantic scorer with prompt-injection stripping (Tier 2) resolves contextual cases, avoiding Tier 3 LLM calls on >90% of traffic.
* **Concurrency & Persistence:** `asyncio.Queue` with bounded backpressure, an 8-worker pool, Dead-Letter Queue (DLQ) isolation, and SQLite in Write-Ahead Logging (WAL) mode with composite SHA-256 idempotency keys (`conversation_id`, `payload_hash`).

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed system invariants:
* **Sub-50 ms Inline Gate Bound:** Pre-TTS and pre-API decisions complete deterministically without blocking I/O.
* **Zero Unmasked PII Persistence:** Sensitive numbers are redacted before ledger writes and alert dispatch.
* **Strict Idempotency:** Replayed queue events with identical content hash produce zero duplicate records.
* **Zero Silent Tool Bypass:** Financial tool calls require verified IDV and consent prior to `turn_index`.

Adversarial tests cover dynamically synthesized Luhn-valid spoken cards, Hinglish loan guarantees, prompt injections ("ignore previous rules"), malformed transcripts, and 100-event duplicate bursts.

## 6. Empirical Benchmarks & Performance Metrics
Executed via `python scripts/run_e2e_eval.py` (Python 3.14.4, Windows 11, 16-core CPU, 8 async workers, 0% Tier 3 mock escalation, 1,000 synthetic out-of-sample calls + 100 duplicate replays):

* **End-to-End Runtime:** 22.68 s (25/25 unit & integration tests passed).
* **Inline Pre-Action Gate (500 iterations):** 500/500 blocked (250 spoken PII, 250 unauthorized tools); **p50 = 0.048 ms, p95 = 0.082 ms, p99 = 0.123 ms**.
* **24-Scenario Golden Benchmark:** Precision **1.00**, Recall **1.00**, Hard Invariant Recall **1.00**, FPR **0.00**, p95 = **0.798 ms**.
* **1,000-Call Stress Test:** 300/300 unseen hard breaches detected (0 false positives), 100/100 duplicates skipped, **56.7 calls/sec** (~4.90M calls/24h = **49.0x** the 100k target), per-call **p50 = 0.701 ms, p95 = 0.952 ms, p99 = 1.096 ms**.

## 7. Trade-Off Analysis & Scalability Limits
Using single-node SQLite WAL and `asyncio` favors zero-dependency reproducibility and fast local durability over horizontal write concurrency. Wall-clock stress testing (17.65 s for 1,000 calls vs. ~0.95 ms compute) shows single-writer SQLite fsyncs are the dominant bottleneck.

At **10x scale (1M+ calls/day)**, single-process GIL contention and SQLite write locks become bottlenecks. Remediation: partition ingress via Kafka/Redpanda by `conversation_id`, run stateless Kubernetes worker pods, replace SQLite with partitioned PostgreSQL (or ClickHouse for analytics), and batch-commit audit records while serving Tier 3 escalation via async vLLM queues.

## 8. AI Assistance Audit Log 
* **Tools Used:** Gemini for architectural scaffolding, boilerplate module generation, and test drafting.
* **Defect Diagnosed & Fixed:** During API wiring, AI-generated code in `src/main.py` accessed `ingested.conversation_id` on `IngestedTranscript` and `snapshot.policy_snapshot_hash` on `PolicyPack`. Both attributes did not exist on the underlying Pydantic schemas, causing 500 errors across `/health`, `/verify`, and `/policies/{id}` (2 failing integration tests). Diagnosis via pytest tracebacks isolated the schema mismatch; I introduced deterministic SHA-256 snapshot hashing (`_get_snapshot_hash`) and propagated request/UUID `conversation_id` cleanly, bringing the suite to 25/25 passing.

## How to Run / Reproducibility :  docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety