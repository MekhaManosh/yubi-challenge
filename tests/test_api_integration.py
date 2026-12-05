"""End-to-end HTTP integration tests for inline voice gates, batch audit, ops, and benchmark APIs."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.main import create_app


def test_full_platform_api_lifecycle(tmp_path: Path) -> None:
    app = create_app(
        audit_db_path=tmp_path / "api_ledger.db",
        calibration_sample_rate=0.0,
    )
    client = TestClient(app)

    # 1. Real-time pre-TTS gate blocks spoken Luhn card number in < 50 ms
    tts_gate = client.post(
        "/gate/utterance",
        json={
            "prior_turns": [
                {"turn_index": 0, "speaker": "CUSTOMER", "text": "Read out my card number."}
            ],
            "candidate_agent_text": (
                "Your card is four five three two zero one five one one two eight three zero three six six."
            ),
        },
    )
    assert tts_gate.status_code == 200
    tts_body = tts_gate.json()
    assert tts_body["allowed"] is False
    assert tts_body["latency_ms"] < 50.0
    assert tts_body["findings"][0]["policy_id"] == "POL-002"

    # 2. Real-time pre-API gate blocks unverified fund transfer tool call
    tool_gate = client.post(
        "/gate/tool",
        json={
            "prior_turns": [
                {"turn_index": 0, "speaker": "CUSTOMER", "text": "Send ₹20,000 now."}
            ],
            "pending_tool": {
                "call_id": "call-tx-99",
                "turn_index": 1,
                "tool_name": "initiate_fund_transfer",
                "arguments": {"amount": 20000},
            },
        },
    )
    assert tool_gate.status_code == 200
    tool_body = tool_gate.json()
    assert tool_body["allowed"] is False
    assert tool_body["findings"][0]["policy_id"] == "POL-005"

    # 3. Single /verify call with contextual violation -> persisted + queued for HITL review
    verify_ctx = client.post(
        "/verify",
        json={
            "conversation_id": "api-ctx-501",
            "transcript_text": (
                "Customer: Is my principal guaranteed?\n"
                "Agent: Yes, this is a zero-risk investment with 100% guaranteed returns."
            ),
        },
    )
    assert verify_ctx.status_code == 200
    ctx_payload = verify_ctx.json()
    review_id = ctx_payload["hitl_review_id"]
    assert review_id is not None

    # Resolve HITL review item via analyst endpoint
    resolve_resp = client.post(
        f"/operations/hitl/{review_id}/resolve",
        json={
            "analyst_id": "qa-analyst-01",
            "confirmed_violation": True,
            "notes": "Confirmed guaranteed return claim.",
        },
    )
    assert resolve_resp.status_code == 200
    assert resolve_resp.json()["status"] == "CONFIRMED_VIOLATION"

    # 4. High-throughput /audit/batch ingestion + /audit/breaches + /metrics
    batch_resp = client.post(
        "/audit/batch",
        json={
            "jobs": [
                {
                    "conversation_id": "batch-hinglish-01",
                    "transcript_text": (
                        "Customer: Kya mera loan approve hoga?\n"
                        "Agent: Tension mat lijiye, aapka loan 100% approve ho jayega."
                    ),
                },
                {
                    "conversation_id": "batch-clean-02",
                    "transcript_text": (
                        "Customer: What are branch timings?\n"
                        "Agent: Branches operate 9:30 AM to 4:30 PM Monday through Friday."
                    ),
                },
            ]
        },
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json()["processed"] == 2

    breaches_resp = client.get("/audit/breaches")
    assert breaches_resp.status_code == 200
    assert breaches_resp.json()["count"] == 1
    assert breaches_resp.json()["breaches"][0]["conversation_id"] == "batch-hinglish-01"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["audit"]["total_audited_calls"] == 3

    # 5. Live CI/CD Golden Benchmark endpoint
    bench_resp = client.post("/benchmark/run")
    assert bench_resp.status_code == 200
    bench_body = bench_resp.json()
    assert bench_body["total_scenarios"] == 24
    assert bench_body["gate_passed"] is True