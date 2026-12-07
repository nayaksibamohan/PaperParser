import dataclasses

from app import rate_limit


def test_key_id_for_anonymous():
    assert rate_limit.key_id_for(None) == "anonymous"
    assert rate_limit.key_id_for("") == "anonymous"


def test_key_id_for_is_stable_and_short():
    a = rate_limit.key_id_for("secret-key-1")
    b = rate_limit.key_id_for("secret-key-1")
    c = rate_limit.key_id_for("secret-key-2")
    assert a == b
    assert a != c
    assert len(a) == 12
    assert "secret-key-1" not in a


def test_disabled_limit_always_allows(monkeypatch):
    disabled = dataclasses.replace(rate_limit.settings, api_rate_limit_per_minute=0)
    monkeypatch.setattr(rate_limit, "settings", disabled)
    for _ in range(100):
        assert rate_limit.check_rate_limit("some-key") is True


def test_limit_allows_up_to_the_configured_count_then_rejects(monkeypatch):
    limited = dataclasses.replace(rate_limit.settings, api_rate_limit_per_minute=3)
    monkeypatch.setattr(rate_limit, "settings", limited)
    key = "test-limit-key"

    assert rate_limit.check_rate_limit(key) is True
    assert rate_limit.check_rate_limit(key) is True
    assert rate_limit.check_rate_limit(key) is True
    assert rate_limit.check_rate_limit(key) is False


def test_different_keys_have_independent_limits(monkeypatch):
    limited = dataclasses.replace(rate_limit.settings, api_rate_limit_per_minute=1)
    monkeypatch.setattr(rate_limit, "settings", limited)

    assert rate_limit.check_rate_limit("key-a-independent") is True
    assert rate_limit.check_rate_limit("key-b-independent") is True
    assert rate_limit.check_rate_limit("key-a-independent") is False
    assert rate_limit.check_rate_limit("key-b-independent") is False
