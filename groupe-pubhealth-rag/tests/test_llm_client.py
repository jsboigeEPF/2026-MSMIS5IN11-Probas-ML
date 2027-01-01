import httpx
import pytest

from src.generation import llm_client


def configure_client(monkeypatch):
    monkeypatch.setattr(llm_client, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "OPENROUTER_MODEL", "provider/test-model")


def test_chat_completion_returns_assistant_text(monkeypatch):
    configure_client(monkeypatch)
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(url, *, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(llm_client.httpx, "post", fake_post)

    result = llm_client.chat_completion([{"role": "user", "content": "Hi"}])

    assert result == "ok"
    assert seen["json"]["model"] == "provider/test-model"
    assert seen["json"]["temperature"] == 0
    assert seen["headers"]["Authorization"] == "Bearer test-key"


def test_chat_completion_requires_key(monkeypatch):
    monkeypatch.setattr(llm_client, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(llm_client, "OPENROUTER_MODEL", "provider/test-model")

    with pytest.raises(llm_client.LLMClientError, match="KEY_OPENROUTER"):
        llm_client.chat_completion([{"role": "user", "content": "Hi"}])


def test_chat_completion_requires_model(monkeypatch):
    monkeypatch.setattr(llm_client, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "OPENROUTER_MODEL", "")

    with pytest.raises(llm_client.LLMClientError, match="OPENROUTER_MODEL"):
        llm_client.chat_completion([{"role": "user", "content": "Hi"}])


def test_chat_completion_reports_timeout_without_secret(monkeypatch):
    configure_client(monkeypatch)

    def fake_post(*args, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(llm_client.httpx, "post", fake_post)

    with pytest.raises(llm_client.LLMClientError, match="délai") as error:
        llm_client.chat_completion([{"role": "user", "content": "Hi"}])

    assert "test-key" not in str(error.value)


def test_chat_completion_reports_http_status(monkeypatch):
    configure_client(monkeypatch)
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(429, request=request)

    class RateLimitedResponse:
        def raise_for_status(self):
            raise httpx.HTTPStatusError("rate limited", request=request, response=response)

    monkeypatch.setattr(llm_client.httpx, "post", lambda *args, **kwargs: RateLimitedResponse())

    with pytest.raises(llm_client.LLMClientError, match="429") as error:
        llm_client.chat_completion([{"role": "user", "content": "Hi"}])

    assert "test-key" not in str(error.value)
