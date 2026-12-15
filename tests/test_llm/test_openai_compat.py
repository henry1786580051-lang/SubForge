"""Exercise OpenAI compatibility through the real SDK's serialized requests."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from subforge.core.llm import call_llm, probe_llm_connection
from subforge.core.llm import check_llm as check_module


@pytest.fixture
def request_client():
    clients = []

    def create(base_url="https://api.openai.com/v1", *, status=200, content="OK"):
        requests = []

        def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            if status != 200:
                return httpx.Response(status, json={"error": {"message": "test failure"}})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }],
                },
            )

        client = openai.OpenAI(
            api_key="test-key",
            base_url=base_url,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        )
        clients.append(client)
        return client, requests

    yield create
    for client in clients:
        client.close()


@pytest.mark.parametrize("model", [
    "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna",
    "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1", "gpt-5.2", "gpt-5.4",
    "gpt-5.5", "gpt-5.6", "o1", "o3", "o3-mini", "o4-mini",
    "gpt-6.1-terra-2026-10-01", "ft:gpt-5-mini:example:subtitles:test",
])
def test_openai_production_uses_completion_budget_and_compatible_sampling(request_client, model):
    client, requests = request_client()
    messages = [{"role": "system", "content": "Translate."}, {"role": "user", "content": "Hi."}]

    call_llm(
        messages, model, client=client, temperature=0.2, top_p=0.9,
        logprobs=True, top_logprobs=2, max_output_tokens=4096,
    )

    assert len(requests) == 1
    request = requests[0]
    assert request["max_completion_tokens"] == 4096
    assert request["messages"] == messages
    assert request["model"] == model
    assert not {"max_tokens", "temperature", "top_p", "logprobs", "top_logprobs"} & request.keys()
    assert not any(key.startswith("_subforge_") for key in request)


@pytest.mark.parametrize(("model", "floor"), [
    ("gpt-6.1-terra", "none"), ("gpt-6.1-sol", "low"), ("gpt-6-astra", "low"),
    ("gpt-6-sol", "none"), ("gpt-6-luna", "none"),
    ("gpt-5", "minimal"), ("gpt-5-mini", "minimal"), ("gpt-5.1", "none"),
    ("gpt-5.2", "none"), ("gpt-5.4", "none"), ("o3", "low"), ("o4-mini", "low"),
])
def test_probe_uses_supported_effort_and_reserves_room_for_visible_answer(request_client, model, floor):
    client, requests = request_client()

    response = probe_llm_connection(client, model)

    assert response.choices[0].message.content == "OK"
    assert len(requests) == 1
    request = requests[0]
    assert request["max_completion_tokens"] == 1024
    assert request["reasoning_effort"] == floor
    assert "max_tokens" not in request
    assert ("temperature" in request) is (floor == "none")


def test_openai_confirmed_repair_uses_reasoning_without_sampling(request_client):
    client, requests = request_client()
    call_llm(
        [], "gpt-6.1-terra", client=client, reasoning_mode="enabled",
        reasoning_effort="low", max_output_tokens=8192, temperature=0,
    )
    assert requests[0]["reasoning_effort"] == "low"
    assert requests[0]["max_completion_tokens"] == 8192
    assert "temperature" not in requests[0]


@pytest.mark.parametrize(("extra", "expected"), [
    ({"max_tokens": 16}, 16),
    ({"max_tokens": 16, "max_completion_tokens": 1024}, 1024),
    ({"max_tokens": 16, "max_completion_tokens": 1024, "max_output_tokens": 4096}, 4096),
])
def test_openai_limits_never_send_both_spellings(request_client, extra, expected):
    client, requests = request_client()
    call_llm([], "gpt-6.1-terra", client=client, **extra)
    assert requests[0]["max_completion_tokens"] == expected
    assert "max_tokens" not in requests[0]


def test_legacy_openai_models_keep_sampling_without_reasoning_fields(request_client):
    client, requests = request_client()
    call_llm([], "gpt-4o-mini", client=client, temperature=0.2, max_output_tokens=512)
    assert requests[0]["temperature"] == 0.2
    assert requests[0]["max_completion_tokens"] == 512
    assert "reasoning_effort" not in requests[0]


@pytest.mark.parametrize("model", ["o1-mini", "o1-preview", "gpt-5-pro", "gpt-5-chat-latest"])
def test_specialized_variants_do_not_get_speculative_effort_controls(request_client, model):
    client, requests = request_client()
    probe_llm_connection(client, model)
    assert "reasoning_effort" not in requests[0]
    assert "temperature" not in requests[0]


@pytest.mark.parametrize("base_url", [
    "https://openrouter.ai/api/v1", "https://custom.example/v1",
    "https://api.openai.com.example/v1",
])
def test_other_provider_contracts_remain_unchanged(request_client, base_url):
    client, requests = request_client(base_url)
    call_llm([], "gpt-6.1-terra", client=client, temperature=0.2, max_tokens=512)
    assert requests[0]["max_tokens"] == 512
    assert requests[0]["temperature"] == 0.2
    assert "max_completion_tokens" not in requests[0]
    assert "reasoning_effort" not in requests[0]


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_probe_does_not_enter_translation_retries(request_client, monkeypatch, status):
    client, requests = request_client(status=status)
    monkeypatch.setattr(
        "subforge.core.llm.client._wait_for_retry",
        lambda *_args: pytest.fail("Connection checks must not wait for task retries"),
    )
    with pytest.raises(openai.APIStatusError):
        probe_llm_connection(client, "gpt-6.1-terra")
    assert len(requests) == 1


@pytest.mark.parametrize("content", [None, "", "<think>Still thinking</think>"])
def test_probe_rejects_http_success_without_visible_answer(request_client, content):
    client, _requests = request_client(content=content)
    with pytest.raises(ValueError):
        probe_llm_connection(client, "gpt-6.1-terra")


@pytest.mark.parametrize("succeeds", [True, False])
def test_cli_probe_uses_shared_adapter_and_closes_its_client(monkeypatch, succeeds):
    client = SimpleNamespace()
    closed = []
    monkeypatch.setattr(check_module, "create_client", lambda *_args, **_kwargs: client)
    monkeypatch.setattr(check_module, "close_client", closed.append)

    def probe(value, model):
        assert value is client
        assert model == "gpt-6.1-terra"
        if not succeeds:
            raise ValueError("No final answer")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])

    monkeypatch.setattr(check_module, "probe_llm_connection", probe)
    result = check_module.check_llm_connection("https://api.openai.com/v1", "private-key", "gpt-6.1-terra")
    assert result[0] is succeeds
    assert closed == [client]
