from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock, patch

from keep.contextmanager.contextmanager import ContextManager
from keep.providers.models.provider_config import ProviderConfig
from keep.providers.openai_provider.openai_provider import (
    OpenaiProvider,
    OpenaiProviderAuthConfig,
)


class _LoopbackOpenAIServer:
    def __init__(self, response_content: str):
        self.response_content = response_content
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                outer.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": json.loads(raw) if raw else {},
                    }
                )
                payload = json.dumps(
                    {
                        "id": "chatcmpl-loopback",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "cb-gemini-flash-high",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": outer.response_content,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_LoopbackOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def _make_context_manager(tmp_path) -> ContextManager:
    return ContextManager(tenant_id="singletenant", workflow_id="wf-openai-test")


def test_openai_provider_passes_custom_base_url_to_loopback_9router(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MANAGER_DIRECTORY", str(tmp_path))
    with _LoopbackOpenAIServer('```json\n{"severity": "critical"}\n```') as server:
        provider = OpenaiProvider(
            context_manager=_make_context_manager(tmp_path),
            provider_id="ninerouter_openai",
            config=ProviderConfig(
                description="9Router OpenAI Provider",
                authentication={
                    "api_key": "sk-test-9router",
                    "base_url": server.base_url,
                },
            ),
        )
        assert provider.authentication_config.base_url == server.base_url

        out = provider._query(
            prompt="Classify alert",
            model="cb-gemini-flash-high",
            max_tokens=128,
        )

    assert out == {"response": {"severity": "critical"}}
    assert len(server.requests) == 1
    assert server.requests[0]["path"] == "/v1/chat/completions"
    assert server.requests[0]["body"]["model"] == "cb-gemini-flash-high"


def test_openai_provider_preserves_default_client_init_when_base_url_omitted(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("STORAGE_MANAGER_DIRECTORY", str(tmp_path))
    provider = OpenaiProvider(
        context_manager=_make_context_manager(tmp_path),
        provider_id="default_openai",
        config=ProviderConfig(
            description="Default OpenAI Provider",
            authentication={
                "api_key": "sk-default-openai",
                "organization_id": "org-123",
            },
        ),
    )
    assert isinstance(provider.authentication_config, OpenaiProviderAuthConfig)
    assert provider.authentication_config.base_url is None

    fake_client = MagicMock()
    fake_choice = MagicMock()
    fake_choice.message.content = "plain text answer"
    fake_client.chat.completions.create.return_value = MagicMock(choices=[fake_choice])

    with patch(
        "keep.providers.openai_provider.openai_provider.OpenAI",
        return_value=fake_client,
    ) as mock_openai_cls:
        out = provider._query(prompt="Hello")

    mock_openai_cls.assert_called_once_with(
        api_key="sk-default-openai",
        organization="org-123",
    )
    assert out == {"response": "plain text answer"}
