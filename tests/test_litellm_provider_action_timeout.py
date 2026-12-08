from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from keep.contextmanager.contextmanager import ContextManager
from keep.exceptions.provider_exception import ProviderException
from keep.providers.litellm_provider.litellm_provider import LitellmProvider
from keep.providers.models.provider_config import ProviderConfig


def _make_provider(
    tmp_path, api_url: str = "http://10.8.0.10:20128/v1", api_key: str = "sk-secret-litellm-999999"
) -> LitellmProvider:
    ctx = ContextManager(tenant_id="singletenant", workflow_id="wf-litellm-action")
    cfg = ProviderConfig(
        description="9Router LiteLLM Action Provider",
        authentication={"api_url": api_url, "api_key": api_key},
    )
    return LitellmProvider(context_manager=ctx, provider_id="ninerouter", config=cfg)


def _fake_ok_response(content: str = "Root cause: disk saturation on /var/lib/docker"):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json = MagicMock(
        return_value={
            "model": "cb-gemini-flash-high",
            "choices": [
                {"message": {"content": content}, "finish_reason": "stop"},
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
    )
    return resp


def test_litellm_provider_notify_delegates_to_query_with_bounded_default_timeout(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("STORAGE_MANAGER_DIRECTORY", str(tmp_path))
    provider = _make_provider(tmp_path)

    with patch("requests.post", return_value=_fake_ok_response()) as mock_post:
        result = provider.notify(
            prompt="Triage firing Tier-0 alert",
            model="cb-gemini-flash-high",
            max_tokens=256,
        )

    assert result["response"] == "Root cause: disk saturation on /var/lib/docker"
    assert result["model"] == "cb-gemini-flash-high"
    mock_post.assert_called_once()
    _, kwargs = mock_post.call_args
    assert kwargs["timeout"] == 10
    assert kwargs["timeout"] <= 15


@pytest.mark.parametrize(
    ("requested_timeout", "expected_timeout"),
    [
        (8, 8.0),
        ("8", 8.0),
        (60, 15.0),
        (120, 15.0),
    ],
)
def test_litellm_provider_caps_timeout_at_15_seconds(
    tmp_path, monkeypatch, requested_timeout, expected_timeout
):
    monkeypatch.setenv("STORAGE_MANAGER_DIRECTORY", str(tmp_path))
    provider = _make_provider(tmp_path)

    with patch("requests.post", return_value=_fake_ok_response()) as mock_post:
        provider.notify(
            prompt="Triage alert",
            model="cb-gemini-flash-high",
            timeout=requested_timeout,
        )

    _, kwargs = mock_post.call_args
    assert kwargs["timeout"] == expected_timeout
    assert kwargs["timeout"] <= 15


def test_litellm_provider_times_out_fast_on_hanging_server_without_secret_leak(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("STORAGE_MANAGER_DIRECTORY", str(tmp_path))
    release_event = threading.Event()

    class HangingHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            release_event.wait(timeout=2.0)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), HangingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    secret_key = "sk-litellm-sensitive-token-1234567890"
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        provider = _make_provider(tmp_path, api_url=base_url, api_key=secret_key)
        started = time.monotonic()
        with pytest.raises(ProviderException) as exc_info:
            provider.notify(
                prompt="Triage alert while 9Router hangs",
                model="cb-gemini-flash-high",
                timeout=0.25,
            )
        elapsed = time.monotonic() - started
        assert elapsed < 1.5
        assert secret_key not in str(exc_info.value)
    finally:
        release_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
