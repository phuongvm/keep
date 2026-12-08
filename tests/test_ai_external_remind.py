from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch

from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from keep.api.models.ai_external import ExternalAIDto
from keep.api.models.db.ai_external import external_ai_transformers
from keep.api.models.db.tenant import Tenant
from keep.api.routes.ai import get_stats
from keep.identitymanager.authenticatedentity import AuthenticatedEntity


class _FakeExternalAIServer:
    def __init__(self):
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
                resp = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeExternalAIServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def test_external_ai_dto_throttles_consecutive_reminders_within_30s(monkeypatch):
    monkeypatch.setenv("KEEP_API_URL", "http://keep-api:8080")
    with _FakeExternalAIServer() as server:
        dto = ExternalAIDto(
            name="Transformers Correlation",
            description="Continuous correlation sidecar",
            api_url=server.base_url,
            api_key="ext-ai-shared-secret",
        )

        def _fake_session_gen():
            yield object()

        with (
            patch(
                "keep.api.utils.tenant_utils.get_or_create_api_key",
                return_value="keep-back-api-key-123",
            ),
            patch("keep.api.core.db.get_session", side_effect=_fake_session_gen),
        ):
            # 1st call sends POST /remind_about_the_client
            dto.remind_about_the_client("keep")
            assert isinstance(dto.last_time_reminded, datetime)
            assert len(server.requests) == 1
            assert server.requests[0]["path"] == "/remind_about_the_client"
            assert server.requests[0]["body"] == {
                "api_key": "ext-ai-shared-secret",
                "tenant_id": "keep",
                "back_api_key": "keep-back-api-key-123",
                "back_api_url": "http://keep-api:8080",
            }

            # 2nd call within 30s must NOT raise AttributeError and must skip POST
            dto.remind_about_the_client("keep")
            assert len(server.requests) == 1

            # Rewind >30s -> 3rd call sends reminder again
            dto.last_time_reminded = datetime.now() - timedelta(seconds=35)
            dto.remind_about_the_client("keep")
            assert len(server.requests) == 2

        # Excluded fields must not leak in serialized DTO output
        serialized = dto.dict()
        assert "api_key" not in serialized
        assert "api_url" not in serialized


def test_ai_stats_endpoint_throttles_across_consecutive_calls_within_30s(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as seed_session:
        seed_session.add(Tenant(id="keep", name="Keep Default"))
        seed_session.commit()

    def _session_gen():
        with Session(engine) as s:
            yield s

    if hasattr(external_ai_transformers, "_last_reminded_by_tenant"):
        external_ai_transformers._last_reminded_by_tenant.clear()

    with _FakeExternalAIServer() as server:
        monkeypatch.setenv("KEEP_API_URL", "http://keep-api:8080")
        monkeypatch.setenv("KEEP_EXTERNAL_AI_TRANSFORMERS_URL", server.base_url)
        monkeypatch.setenv("KEEP_EXTERNAL_AI_TRANSFORMERS_API_KEY", "ext-key-stats")

        with (
            patch("keep.api.core.db.engine", engine),
            patch("keep.api.core.db.get_session", side_effect=_session_gen),
            patch(
                "keep.api.utils.tenant_utils.get_or_create_api_key",
                return_value="back-key-stats",
            ),
            patch("keep.api.routes.ai.get_alerts_count", return_value=12),
            patch("keep.api.routes.ai.get_first_alert_datetime", return_value=None),
            patch("keep.api.routes.ai.get_incidents_count", return_value=3),
        ):
            auth = AuthenticatedEntity(tenant_id="keep", email="ops@example.com")
            stats_first = get_stats(authenticated_entity=auth)
            stats_second = get_stats(authenticated_entity=auth)

    assert stats_first["alerts_count"] == 12
    assert stats_second["incidents_count"] == 3
    assert len(stats_first["algorithm_configs"]) == 1
    assert len(server.requests) == 1
