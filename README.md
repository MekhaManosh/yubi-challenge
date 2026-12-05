# AI Voice Agent Safety & Invariant Verification Platform ## How to Run / Reproducibility :  docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety

**Yubi Engineering Campus Challenge — Problem Statement 4**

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


