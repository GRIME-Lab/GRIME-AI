#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""NEON token and USGS key checks: request headers, result lines and rate-limit notes.
The HTTP requests are replaced by recorded responses; no network access."""
import pytest
import requests

from GRIME_AI.dialogs.api_keys import api_key_verifier as v
from GRIME_AI.usgs.usgs_service import WATER_DATA_API


class FakeResponse:
    def __init__(self, status=200, reason="OK", headers=None, text=""):
        self.status_code, self.reason, self.headers, self.text = status, reason, headers or {}, text


@pytest.fixture
def http(monkeypatch):
    calls = []
    state = {"response": FakeResponse(), "raise": None}

    def fake_get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": headers, "timeout": timeout})
        if state["raise"]:
            raise state["raise"]
        return state["response"]

    monkeypatch.setattr(v.requests, "get", fake_get)
    state["calls"] = calls
    return state


def result_line(lines):
    return next(l for l in lines if l.lstrip().startswith("Result:"))


RATE = {"X-Ratelimit-Limit": "1000", "X-Ratelimit-Remaining": "998", "X-Ratelimit-Reset": "1"}


def test_mask_never_shows_the_key():
    assert v._mask("") == "(none)"
    assert v._mask("abc123") == "*****"


def test_rate_note():
    assert len(v._rate_note(200, 200, "key")) == 1
    note = v._rate_note(1000, 200, "token")
    assert "5x" in note[1] and "token" in note[1]


# ----------------------------------------------------------------------------------------------------------------------
# NEON
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("token", ["", "   ", None])
def test_neon_without_token_sends_nothing(http, token):
    ok, lines = v.verify_neon_token(token)
    assert not ok and http["calls"] == []
    assert "no token provided" in result_line(lines)


def test_neon_accepted(http):
    http["response"] = FakeResponse(headers=RATE)
    ok, lines = v.verify_neon_token("  s3cr3t  ")
    assert ok
    assert http["calls"][0]["headers"] == {"X-API-Token": "s3cr3t"}
    assert http["calls"][0]["url"] == v._NEON_TEST_URL and http["calls"][0]["timeout"] == v._TIMEOUT
    assert "token accepted" in result_line(lines)
    text = "\n".join(lines)
    assert "998 of 1000" in text and "Rate reset:       ~1 second" in text and "5x" in text
    assert "s3cr3t" not in text


def test_neon_custom_endpoint(http):
    v.verify_neon_token("tok", endpoint="https://example.org/api/v0/")
    assert http["calls"][0]["url"] == "https://example.org/api/v0/products/DP1.00001.001"


@pytest.mark.parametrize("status", [401, 403])
def test_neon_rejected_shows_detail(http, status):
    http["response"] = FakeResponse(status, "Forbidden", text="  invalid token  ")
    ok, lines = v.verify_neon_token("tok")
    assert not ok and "rejected" in result_line(lines)
    assert lines[-1].endswith("invalid token")


def test_neon_unexpected_status_and_missing_rate_headers(http):
    http["response"] = FakeResponse(503, "Service Unavailable")
    ok, lines = v.verify_neon_token("tok")
    assert not ok and "UNEXPECTED" in result_line(lines)
    assert any("Rate limit:       Not available" in l for l in lines)


@pytest.mark.parametrize("exc, text", [
    (requests.exceptions.ConnectionError(), "network error"),
    (requests.exceptions.Timeout(), "timed out after 10s"),
    (RuntimeError("boom"), "boom"),
])
def test_neon_request_errors(http, exc, text):
    http["raise"] = exc
    ok, lines = v.verify_neon_token("tok")
    assert not ok and text in result_line(lines)


# ----------------------------------------------------------------------------------------------------------------------
# USGS
# ----------------------------------------------------------------------------------------------------------------------
def test_usgs_uses_current_water_data_api(http):
    v.verify_usgs_key("k")
    assert http["calls"][0]["url"].startswith(WATER_DATA_API + "/")


def test_usgs_key_accepted(http):
    http["response"] = FakeResponse(headers={**RATE, "Api-Version": "1.2"})
    ok, lines = v.verify_usgs_key(" key ")
    assert ok and http["calls"][0]["headers"] == {"X-Api-Key": "key"}
    assert "key accepted" in result_line(lines)
    assert any("API version:      1.2" in l for l in lines)
    assert not any("signup" in l for l in lines)


@pytest.mark.parametrize("key", ["", "   ", None])
def test_usgs_anonymous(http, key):
    http["response"] = FakeResponse(headers={"X-Ratelimit-Limit": "200", "X-Ratelimit-Remaining": "199"})
    ok, lines = v.verify_usgs_key(key)
    assert ok and http["calls"][0]["headers"] == {}
    assert "anonymous access" in result_line(lines)
    assert any("signup" in l for l in lines)
    assert any("(none" in l for l in lines if l.lstrip().startswith("Key:"))


@pytest.mark.parametrize("status, word", [(401, "rejected"), (403, "rejected"), (500, "UNEXPECTED")])
def test_usgs_failures_show_detail(http, status, word):
    http["response"] = FakeResponse(status, "Error", text="x" * 200)
    ok, lines = v.verify_usgs_key("key")
    assert not ok and word in result_line(lines)
    assert lines[-1] == "  Detail:           " + "x" * 120


def test_usgs_network_error(http):
    http["raise"] = requests.exceptions.ConnectionError()
    ok, lines = v.verify_usgs_key("key")
    assert not ok and "network error" in result_line(lines)
