#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Shared HTTP policy: every request has a timeout, retries are bounded, and failures raise or report False.
Requests are answered by a stand-in; no network access."""
import pytest
import requests

from GRIME_AI import http_client as hc


class FakeResponse:
    def __init__(self, status=200, content=b"img", text="page"):
        self.status_code, self.content, self.text = status, content, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


@pytest.fixture
def sent(monkeypatch):
    """Record every request that reaches requests.Session and answer with state['response']."""
    state = {"calls": [], "response": FakeResponse(), "raise": None}

    def fake_request(self, method, url, **kwargs):
        state["calls"].append((method, url, kwargs))
        if state["raise"]:
            raise state["raise"]
        return state["response"]

    monkeypatch.setattr(requests.Session, "request", fake_request)
    return state


def test_every_request_gets_the_default_timeout(sent):
    hc.TimeoutSession().get("https://example.org/a")
    assert sent["calls"][0][2]["timeout"] == hc.DEFAULT_TIMEOUT


def test_a_given_timeout_is_kept(sent):
    hc.TimeoutSession(timeout=(1, 2)).get("https://example.org/a", timeout=(9, 9))
    assert sent["calls"][0][2]["timeout"] == (9, 9)


def test_session_retries_are_bounded():
    adapter = hc.TimeoutSession().get_adapter("https://example.org")
    retry = adapter.max_retries
    assert retry.total == 3 and set(retry.status_forcelist) == {500, 502, 503, 504}
    assert "POST" not in retry.allowed_methods


def test_get(sent):
    hc.get("https://example.org/a", params={"q": 1})
    method, url, kw = sent["calls"][0]
    assert (method, url, kw["params"], kw["timeout"]) == ("GET", "https://example.org/a", {"q": 1}, hc.DEFAULT_TIMEOUT)
    hc.get("https://example.org/b", timeout=3)
    assert sent["calls"][1][2]["timeout"] == 3


def test_get_bytes_and_text(sent):
    assert hc.get_bytes("https://example.org/i.jpg") == b"img"
    assert sent["calls"][0][2]["timeout"] == hc.IMAGE_TIMEOUT
    assert hc.get_text("https://example.org/p") == "page"


@pytest.mark.parametrize("fn", [hc.get_bytes, hc.get_text])
def test_http_errors_raise(sent, fn):
    sent["response"] = FakeResponse(404)
    with pytest.raises(requests.HTTPError):
        fn("https://example.org/x")


@pytest.mark.parametrize("status, expected", [(200, True), (404, True), (503, False)])
def test_is_reachable(sent, status, expected):
    sent["response"] = FakeResponse(status)
    assert hc.is_reachable("https://example.org") is expected
    method, _, kw = sent["calls"][0]
    assert method == "HEAD" and kw["allow_redirects"] is True and kw["timeout"] == (3, 5)


def test_is_reachable_never_raises(sent):
    sent["raise"] = requests.ConnectionError("down")
    assert hc.is_reachable("https://example.org") is False
