"""
Integration tests for the translation API.

Run against a live server:
    uvicorn serving.api.main:app --port 8080 &
    pytest tests/test_api.py -v

Or against a mock (unit tests):
    pytest tests/test_api.py -v -k "not integration"
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from serving.api.main import app
from serving.api.core.vllm_client import VLLMClient


SAMPLE_REQUESTS = json.loads(
    (Path(__file__).parent / "fixtures/sample_requests.json").read_text()
)


@pytest.fixture
def mock_vllm():
    """Mock vLLM client returning a fixed Russian translation."""
    mock = AsyncMock(spec=VLLMClient)
    mock.complete.return_value = ("Кроссовки Nike Air Max 97 мужские белые размер 42", 50)
    return mock


@pytest.fixture
def client(mock_vllm):
    import serving.api.core.vllm_client as vllm_module
    vllm_module.vllm_client = mock_vllm
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_translate_title(client):
    payload = {"text": "Nike Air Max 97 男款运动鞋", "content_type": "title"}
    resp = client.post("/translate/", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["translation"]
    assert data["content_type"] == "title"
    assert data["source_text"] == payload["text"]


def test_translate_attribute(client):
    payload = {
        "text": "白色",
        "content_type": "attribute",
        "attribute_name": "颜色",
    }
    resp = client.post("/translate/", json=payload)
    assert resp.status_code == 200
    assert resp.json()["content_type"] == "attribute"


def test_translate_empty_text_rejected(client):
    resp = client.post("/translate/", json={"text": "", "content_type": "title"})
    assert resp.status_code == 422


def test_translate_too_long_text_rejected(client):
    resp = client.post("/translate/", json={"text": "长" * 2001, "content_type": "title"})
    assert resp.status_code == 422


def test_batch_translate(client):
    payload = {"items": SAMPLE_REQUESTS}
    resp = client.post("/translate/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_items"] == len(SAMPLE_REQUESTS)
    assert len(data["results"]) == len(SAMPLE_REQUESTS)


def test_batch_too_many_items_rejected(client):
    items = [{"text": "测试", "content_type": "title"}] * 51
    resp = client.post("/translate/batch", json={"items": items})
    assert resp.status_code == 422


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"http_requests_total" in resp.content
