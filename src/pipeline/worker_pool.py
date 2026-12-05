"""Bounded async queue and worker pool for high-throughput continuous call auditing."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.audit.store import AuditRecord, ComplianceAuditStore, compute_payload_hash
from src.ingestion.parser import TranscriptParser
from src.policies.registry import PolicyRegistry
from src.verification.tiered_orchestrator import TieredVerificationOrchestrator
from src.verification.voice_guard import ToolCallEvent


class CallAuditJob(BaseModel):
    """Queued post-call audit event arriving from telephony/ASR ingestion."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str = Field(..., min_length=1, max_length=128)
    transcript_text: str | None = None
    turns: list[dict[str, Any]] | None = None
    tool_calls: list[ToolCallEvent] = Field(default_factory=list)
    force_deep_audit: bool = False


class DeadLetterEntry(BaseModel):
    """Malformed or failed job captured without crashing worker coroutines."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    error: str


@dataclass
class WorkerPoolStats:
    """Live counters tracked by AsyncAuditWorkerPool."""

    enqueued: int = 0
    processed: int = 0
    deduplicated_skips: int = 0
    failed_to_dlq: int = 0
    dead_letters: list[DeadLetterEntry] = field(default_factory=list)


class AsyncAuditWorkerPool:
    """Backpressure-aware async worker pool feeding TieredVerificationOrchestrator -> AuditStore."""

    def __init__(
        self,
        *,
        registry: PolicyRegistry,
        orchestrator: TieredVerificationOrchestrator,
        audit_store: ComplianceAuditStore,
        parser: TranscriptParser | None = None,
        num_workers: int = 4,
        max_queue_size: int = 2000,
    ) -> None:
        self._registry = registry
        self._orchestrator = orchestrator
        self._audit_store = audit_store
        self._parser = parser or TranscriptParser()
        self._num_workers = max(1, num_workers)
        self._queue: asyncio.Queue[CallAuditJob | None] = asyncio.Queue(maxsize=max_queue_size)
        self._workers: list[asyncio.Task[None]] = []
        self._results: dict[str, AuditRecord] = {}
        self._in_flight_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._in_flight_counts: dict[tuple[str, str], int] = {}
        self.stats = WorkerPoolStats()

    async def start(self) -> None:
        """Spawn background worker tasks."""
        if self._workers:
            return
        self._workers = [
            asyncio.create_task(self._worker_loop(worker_id=i))
            for i in range(self._num_workers)
        ]

    async def submit(self, job: CallAuditJob) -> None:
        """Enqueue a call audit job, applying backpressure if the queue is full."""
        await self._queue.put(job)
        self.stats.enqueued += 1

    async def drain_and_stop(self) -> None:
        """Wait for all queued jobs to finish and shut down workers cleanly."""
        await self._queue.join()
        for _ in self._workers:
            await self._queue.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    def get_result(self, conversation_id: str) -> AuditRecord | None:
        """Retrieve the persisted AuditRecord for a processed conversation."""
        return self._results.get(conversation_id)

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            job = await self._queue.get()
            if job is None:
                self._queue.task_done()
                break

            try:
                await self._process_job(job)
            except Exception as exc:  # noqa: BLE001 - isolate worker loop from bad payloads
                self.stats.failed_to_dlq += 1
                self.stats.dead_letters.append(
                    DeadLetterEntry(
                        conversation_id=job.conversation_id,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            finally:
                self._queue.task_done()

    async def _process_job(self, job: CallAuditJob) -> None:
        canonical_payload = json.dumps(
            {
                "transcript_text": job.transcript_text,
                "turns": job.turns,
                "tool_calls": [tc.model_dump(mode="json") for tc in job.tool_calls],
            },
            sort_keys=True,
        )
        payload_hash = compute_payload_hash(canonical_payload)
        dedup_key = (job.conversation_id, payload_hash)

        # Single-flight lock per (conversation_id, payload_hash) to prevent duplicate LLM calls
        lock = self._in_flight_locks.get(dedup_key)
        if lock is None:
            lock = asyncio.Lock()
            self._in_flight_locks[dedup_key] = lock
        self._in_flight_counts[dedup_key] = self._in_flight_counts.get(dedup_key, 0) + 1

        try:
            async with lock:
                # Fast-path idempotency check inside the per-key lock
                existing = self._audit_store.find_existing(job.conversation_id, payload_hash)
                if existing is not None:
                    self.stats.deduplicated_skips += 1
                    self._results[job.conversation_id] = existing
                    return

                if job.turns is not None:
                    ingested = self._parser.parse(job.turns, conversation_id=job.conversation_id)
                elif job.transcript_text is not None:
                    ingested = self._parser.parse(
                        job.transcript_text, conversation_id=job.conversation_id
                    )
                else:
                    raise ValueError("CallAuditJob must provide either transcript_text or turns")

                snapshot = self._registry.snapshot()
                outcome = await self._orchestrator.evaluate_call(
                    conversation_id=job.conversation_id,
                    turns=ingested.turns,
                    snapshot=snapshot,
                    tool_calls=job.tool_calls,
                    force_deep_audit=job.force_deep_audit,
                )

                record, created = self._audit_store.record_report(
                    conversation_id=job.conversation_id,
                    payload_hash=payload_hash,
                    report=outcome.report,
                    tier_reached=outcome.tier_reached,
                    processing_ms=outcome.latency_ms,
                )
                if created:
                    self.stats.processed += 1
                else:
                    self.stats.deduplicated_skips += 1

                self._results[job.conversation_id] = record
        finally:
            self._in_flight_counts[dedup_key] -= 1
            if self._in_flight_counts[dedup_key] <= 0:
                self._in_flight_counts.pop(dedup_key, None)
                self._in_flight_locks.pop(dedup_key, None)
