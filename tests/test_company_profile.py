"""Tests for the company descriptions in src/ingestion/company_profile.py, with a fake client."""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from src.ingestion import company_profile


class FakeClient:
    """Test double for anthropic.Anthropic that returns a prepared answer or raises a prepared error."""

    def __init__(self, outcome: Any) -> None:
        self.messages = SimpleNamespace(create=self._create)
        self.outcome = outcome
        self.requests: list[dict[str, Any]] = []

    def _create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=self.outcome)], stop_reason='end_turn')


@pytest.fixture
def cache_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirects the cache to a temporary file and sets an API key."""
    path = tmp_path / 'cache.json'
    monkeypatch.setattr(company_profile, 'CACHE_FILE', str(path))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-key')
    return path


def use_client(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> FakeClient:
    """Replaces the Claude client by a fake client."""
    client = FakeClient(outcome)
    monkeypatch.setattr(company_profile.anthropic, 'Anthropic', lambda **kwargs: client)
    return client


def test_profile_is_requested_once_and_cached(cache_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = use_client(monkeypatch, json.dumps({'full_name': 'Other', 'description': 'Sells software.'}))

    first = company_profile.fetch_company_profile('SAP.DE', 'SAP SE', 'test-model')
    second = company_profile.fetch_company_profile('SAP.DE', 'SAP SE', 'test-model')

    assert first == second == {'full_name': 'SAP SE', 'description': 'Sells software.'}
    assert len(client.requests) == 1
    assert client.requests[0]['model'] == 'test-model'
    assert json.loads(cache_file.read_text(encoding='utf-8')) == {'SAP.DE': first}


@pytest.mark.parametrize('outcome', [
    'no JSON',
    anthropic.APIConnectionError(request=httpx2.Request('POST', 'https://api.anthropic.com/v1/messages')),
])
def test_failed_requests_return_a_placeholder_and_are_not_cached(
        outcome: Any, cache_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_client(monkeypatch, outcome)

    profile = company_profile.fetch_company_profile('SAP.DE', 'SAP SE', 'test-model')

    assert profile['description'] in company_profile.FALLBACK_DESCRIPTIONS
    assert not cache_file.exists()
