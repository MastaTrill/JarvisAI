import socket

import pytest
from fastapi import HTTPException

from src.api.models_external_api import _validated_external_endpoint
from src.infra import url_guard


def _fake_resolver(mapping):
    def _resolve(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, port)) for addr in mapping[host]]
    return _resolve


def test_external_endpoint_rejects_private_and_file_urls(monkeypatch):
    monkeypatch.delenv("JARVIS_ALLOW_PRIVATE_WEBHOOKS", raising=False)
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", _fake_resolver({"models.internal": ["10.0.0.8"]}))
    with pytest.raises(HTTPException) as private:
        _validated_external_endpoint("http://models.internal:8080")
    assert private.value.status_code == 400
    with pytest.raises(HTTPException) as file_url:
        _validated_external_endpoint("file:///tmp/model")
    assert file_url.value.status_code == 400


def test_external_endpoint_allows_public_https(monkeypatch):
    monkeypatch.delenv("JARVIS_ALLOW_PRIVATE_WEBHOOKS", raising=False)
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", _fake_resolver({"models.example": ["93.184.216.34"]}))
    assert _validated_external_endpoint("https://models.example/serve/") == "https://models.example/serve"
