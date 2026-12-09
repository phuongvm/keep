from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from keep.api.bl.ai_suggestion_bl import AISuggestionBl
from keep.api.models.alert import AlertDto
from keep.api.models.db.ai_suggestion import AIFeedback, AISuggestion  # noqa: F401
from keep.api.models.db.tenant import Tenant
from keep.api.models.incident import IncidentDto


class _Loopback9RouterServer:
    def __init__(self, status_code: int, payload: dict[str, Any]):
        self.status_code = status_code
        self.payload = payload
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                outer.requests.append(
                    {
                        "path": self.path,
                        "body": json.loads(raw) if raw else {},
                    }
                )
                body_bytes = json.dumps(outer.payload).encode("utf-8")
                self.send_response(outer.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_Loopback9RouterServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def sqlite_session() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Tenant(id="keep", name="Keep Default"))
        session.commit()
        yield session


def _sample_alerts() -> list[AlertDto]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return [
        AlertDto(
            id=str(uuid.uuid4()),
            name="HighDiskUsage",
            status="firing",
            lastReceived=now_iso,
            environment="production",
            service="monitor-vm-01",
            source=["prometheus"],
            message="Disk /var/lib/docker at 94% Bearer sk-alert-secret-token-123456",
            description="Disk pressure on monitor-vm-01",
            severity="critical",
            fingerprint="fp-disk-1",
        ),
        AlertDto(
            id=str(uuid.uuid4()),
            name="ContainerRestartWarning",
            status="firing",
            lastReceived=now_iso,
            environment="production",
            service="monitor-vm-01",
            source=["checkmk"],
            message="Checkmk service check degraded",
            description="Correlated container pressure",
            severity="warning",
            fingerprint="fp-cmk-2",
        ),
    ]


def test_suggest_incidents_fails_over_and_parses_markdown_fenced_json_and_commits(
    sqlite_session: Session, monkeypatch
):
    fenced_clustering = (
        "```json\n"
        + json.dumps(
            {
                "incidents": [
                    {
                        "incident_name": "monitor-vm-01 disk & container pressure",
                        "alerts": [1, 2],
                        "reasoning": "Both alerts originate from disk exhaustion on monitor-vm-01.",
                        "severity": "critical",
                        "recommended_actions": ["Prune unused container images"],
                        "confidence_score": 0.93,
                        "confidence_explanation": "Same host and timestamp window.",
                    }
                ]
            }
        )
        + "\n```"
    )
    standby_payload = {
        "id": "cmpl-suggest-1",
        "model": "cb-gemini-flash-high",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": fenced_clustering},
                "finish_reason": "stop",
            }
        ],
    }

    with (
        _Loopback9RouterServer(503, {"error": "primary unavailable"}) as rung1,
        _Loopback9RouterServer(200, standby_payload) as rung2,
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-9router-suggest-key-123456")
        monkeypatch.setenv("OPENAI_BASE_URL", rung1.base_url)
        monkeypatch.setenv("NINEROUTER_STANDBY_BASE", rung2.base_url)
        monkeypatch.setenv("OPENAI_MODEL_NAME", "cb-gemini-flash-high")

        bl = AISuggestionBl(tenant_id="keep", session=sqlite_session)
        alerts = _sample_alerts()
        suggestion = bl.suggest_incidents(
            alerts_dto=alerts,
            topology_data=[],
            user_id="commander@example.com",
        )

    assert len(rung1.requests) == 1
    assert len(rung2.requests) == 1
    # Verify system prompt explicitly includes exact required JSON schema keys
    sent_system_prompt = rung2.requests[0]["body"]["messages"][0]["content"]
    for required_key in (
        '"incident_name"',
        '"alerts"',
        '"reasoning"',
        '"severity"',
        '"recommended_actions"',
        '"confidence_score"',
        '"confidence_explanation"',
    ):
        assert required_key in sent_system_prompt

    # Verify untrusted alert payload was scrubbed & fenced before reaching 9Router
    sent_user_prompt = rung2.requests[0]["body"]["messages"][1]["content"]
    assert "sk-alert-secret-token-123456" not in sent_user_prompt
    assert "<UNTRUSTED_ALERT_DATA" in sent_user_prompt

    assert suggestion.suggestion_id
    assert len(suggestion.incident_suggestion) == 1
    suggested_inc = suggestion.incident_suggestion[0]
    assert suggested_inc.name == "monitor-vm-01 disk & container pressure"
    assert suggested_inc.alerts_count == 2

    # Verify committing selected suggestion persists via IncidentBl cleanly
    fake_incident_bl = MagicMock()
    created_dto = IncidentDto(
        id=uuid.uuid4(),
        user_generated_name=suggested_inc.name,
        alerts_count=2,
        alert_sources=["prometheus", "checkmk"],
        services=["monitor-vm-01"],
        severity="critical",
        status="firing",
        is_predicted=False,
        is_candidate=False,
    )
    fake_incident_bl.create_incident.return_value = created_dto
    fake_incident_bl.add_alerts_to_incident = AsyncMock(return_value=None)

    committed = asyncio.run(
        bl.commit_incidents(
            suggestion_id=uuid.UUID(suggestion.suggestion_id),
            incidents_with_feedback=[
                {
                    "accepted": True,
                    "original_suggestion": suggested_inc.dict(),
                    "changes": {},
                    "incident": {
                        **suggested_inc.dict(),
                        "alerts": [a.dict() for a in alerts],
                    },
                }
            ],
            user_id="commander@example.com",
            incident_bl=fake_incident_bl,
        )
    )
    assert len(committed) == 1
    fake_incident_bl.create_incident.assert_called_once()
    fake_incident_bl.add_alerts_to_incident.assert_awaited_once_with(
        created_dto.id, ["fp-disk-1", "fp-cmk-2"]
    )


@pytest.mark.parametrize(
    "bad_content",
    [None, "```json\n{malformed-json-output\n```"],
)
def test_suggest_incidents_handles_null_or_malformed_output_without_secret_leak(
    sqlite_session: Session, monkeypatch, caplog, bad_content
):
    secret_key = "sk-9router-ultra-secret-key-77777777"
    bad_payload = {
        "id": "cmpl-bad",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": bad_content},
                "finish_reason": "length",
            }
        ],
    }
    with _Loopback9RouterServer(200, bad_payload) as rung1:
        monkeypatch.setenv("OPENAI_API_KEY", secret_key)
        monkeypatch.setenv("OPENAI_BASE_URL", rung1.base_url)
        monkeypatch.setenv("NINEROUTER_STANDBY_BASE", rung1.base_url)

        bl = AISuggestionBl(tenant_id="keep", session=sqlite_session)
        with caplog.at_level(logging.WARNING):
            with pytest.raises(HTTPException) as exc_info:
                bl.suggest_incidents(
                    alerts_dto=_sample_alerts(),
                    topology_data=[],
                    user_id="commander@example.com",
                )

    assert exc_info.value.status_code == 500
    assert secret_key not in str(exc_info.value.detail)
    for rec in caplog.records:
        assert secret_key not in rec.getMessage()
