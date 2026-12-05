"""Typed 12-factor configuration with safe offline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    db_path: str = "/tmp/yubi_audit.db"
    postgres_dsn: str | None = None
    evaluator_version: str = "1.0.0-deterministic"
    customer_id_salt: str = "yubi-local-pseudonym-salt-v1"
    api_key: str | None = None

    # Resource & backpressure bounds
    max_payload_bytes: int = 524_288
    max_messages_per_conversation: int = 500
    max_message_chars: int = 16_384
    max_concurrent_evaluations: int = 32
    max_active_buffers: int = 10_000

    # Token-bucket rate limiting
    rate_limit_rps: float = 250.0
    rate_limit_burst: int = 500

    # Optional contextual semantic evaluator
    semantic_provider: str = "local_contextual"  # "disabled" | "local_contextual" | "http_llm"
    llm_endpoint_url: str | None = None
    llm_api_key: str | None = None
    llm_model_name: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 3.0
    llm_max_retries: int = 2
    llm_circuit_breaker_threshold: int = 5

    retain_raw_transcripts: bool = False

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            db_path=os.getenv("YUBI_DB_PATH", "/tmp/yubi_audit.db"),
            postgres_dsn=os.getenv("YUBI_POSTGRES_DSN") or None,
            evaluator_version=os.getenv("YUBI_EVALUATOR_VERSION", "1.0.0-deterministic"),
            customer_id_salt=os.getenv("YUBI_CUSTOMER_SALT", "yubi-local-pseudonym-salt-v1"),
            api_key=os.getenv("YUBI_API_KEY") or None,
            max_payload_bytes=int(os.getenv("YUBI_MAX_PAYLOAD_BYTES", "524288")),
            max_messages_per_conversation=int(os.getenv("YUBI_MAX_MESSAGES", "500")),
            max_message_chars=int(os.getenv("YUBI_MAX_MESSAGE_CHARS", "16384")),
            max_concurrent_evaluations=int(os.getenv("YUBI_MAX_CONCURRENCY", "32")),
            rate_limit_rps=float(os.getenv("YUBI_RATE_LIMIT_RPS", "250.0")),
            rate_limit_burst=int(os.getenv("YUBI_RATE_LIMIT_BURST", "500")),
            semantic_provider=os.getenv("YUBI_SEMANTIC_PROVIDER", "local_contextual"),
            llm_endpoint_url=os.getenv("YUBI_LLM_ENDPOINT_URL") or None,
            llm_api_key=os.getenv("YUBI_LLM_API_KEY") or None,
            llm_model_name=os.getenv("YUBI_LLM_MODEL", "gpt-4o-mini"),
            llm_timeout_seconds=float(os.getenv("YUBI_LLM_TIMEOUT_SEC", "3.0")),
            llm_max_retries=int(os.getenv("YUBI_LLM_MAX_RETRIES", "2")),
            retain_raw_transcripts=os.getenv("YUBI_RETAIN_RAW_TRANSCRIPTS", "false").lower() == "true",
        )