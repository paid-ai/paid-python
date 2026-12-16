import importlib

import pytest

from paid.tracing.context_data import ContextData
from paid.tracing.signal import cost_attributed_signal

signal_module = importlib.import_module("paid.tracing.signal")


@pytest.fixture
def sent(monkeypatch):
    """Records the client options and the events sent, inside a tracing context."""
    record: dict[str, list[dict]] = {"clients": [], "events": []}

    class FakeEventsClient:
        def create(self, **event):
            record["events"].append(event)
            return {"ok": True}

    class FakePaid:
        def __init__(self, **options):
            record["clients"].append(options)
            self.events = FakeEventsClient()

    monkeypatch.setattr(signal_module, "Paid", FakePaid)
    monkeypatch.setattr(signal_module, "get_token", lambda: "api-token")
    ContextData.set_context_key("external_customer_id", "cust-ext-123")
    ContextData.set_context_key("external_agent_id", "prod-ext-456")
    ContextData.set_context_key("paid_scope_id", 1001)
    yield record
    ContextData.reset_context()


def test_cost_attributed_signal_creates_an_event(sent):
    response = cost_attributed_signal("invoice.created", data={"k": "v"}, idempotency_key="idem-1")

    assert response == {"ok": True}
    assert sent["clients"] == [{"token": "api-token"}]
    assert sent["events"] == [
        {
            "event_name": "invoice.created",
            "customer": "cust-ext-123",
            "product": "prod-ext-456",
            "payload": {"k": "v", "paid": {"paid_scope_id": 1001}},
            "dedupe_key": "idem-1",
        }
    ]


def test_cost_attributed_signal_without_an_idempotency_key_is_never_a_duplicate(sent):
    cost_attributed_signal("invoice.created")
    cost_attributed_signal("invoice.created")

    first, second = (event["dedupe_key"] for event in sent["events"])
    assert first and second and first != second


def test_cost_attributed_signal_passes_version_and_beta_to_the_client(sent):
    cost_attributed_signal("invoice.created", version="2026-12-16", beta="events=v1")

    assert sent["clients"] == [{"token": "api-token", "version": "2026-12-16", "beta": "events=v1"}]


def test_cost_attributed_signal_raises_for_missing_context(monkeypatch):
    monkeypatch.setattr(signal_module, "get_token", lambda: "api-token")
    with pytest.raises(RuntimeError, match="must be called inside @paid_tracing"):
        cost_attributed_signal("invoice.created", data={"k": "v"})


def test_cost_attributed_signal_raises_for_invalid_input():
    with pytest.raises(ValueError, match="non-empty event_name"):
        cost_attributed_signal("")
