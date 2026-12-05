#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""NEON and USGS key storage: defaults, saving, clearing and command-line overrides, in a temporary
GRIME-AI settings folder."""
from types import SimpleNamespace

import pytest

from GRIME_AI.dialogs.api_keys import api_key_manager as akm


@pytest.fixture
def mgr(user_root):
    return akm.APIKeyManager()


def ini(user_root):
    return (user_root / "Settings" / "api_keys.ini")


def test_defaults(mgr, user_root):
    assert mgr.get_neon_token() is None and mgr.get_usgs_key() is None
    assert mgr.get_neon_endpoint() == "https://data.neonscience.org/api/v0/"
    assert mgr.get_usgs_endpoint() == "https://api.waterdata.usgs.gov/nims/v0"
    assert not ini(user_root).exists()                        # nothing written until a save


def test_save_and_reload(mgr, user_root):
    mgr.save(neon_token=" tok ", usgs_key="key", neon_endpoint=" https://n/ ", usgs_endpoint="https://u")
    again = akm.APIKeyManager()
    assert (again.get_neon_token(), again.get_usgs_key()) == ("tok", "key")
    assert (again.get_neon_endpoint(), again.get_usgs_endpoint()) == ("https://n/", "https://u")
    assert "[api_keys]" in ini(user_root).read_text()


def test_save_leaves_unspecified_values_unchanged(mgr):
    mgr.save(neon_token="tok", usgs_key="key")
    mgr.save(usgs_key="new")
    again = akm.APIKeyManager()
    assert (again.get_neon_token(), again.get_usgs_key()) == ("tok", "new")


def test_blank_values_read_as_unset(mgr):
    mgr.save(neon_token="   ", usgs_endpoint="")
    assert mgr.get_neon_token() is None and mgr.get_usgs_endpoint() == akm._DEFAULT_USGS_EP


@pytest.mark.parametrize("neon, usgs, expected", [(True, True, (None, None)), (True, False, (None, "key")),
                                                  (False, True, ("tok", None))])
def test_clear(mgr, neon, usgs, expected):
    mgr.save(neon_token="tok", usgs_key="key", usgs_endpoint="https://u")
    mgr.clear(neon=neon, usgs=usgs)
    again = akm.APIKeyManager()
    assert (again.get_neon_token(), again.get_usgs_key()) == expected
    assert again.get_usgs_endpoint() == "https://u"            # endpoints are kept


def test_cli_overrides_are_not_saved(mgr, tmp_path):
    key_file = tmp_path / "usgs.txt"
    key_file.write_text("  from-file \n")
    mgr.save(neon_token="stored")
    mgr.apply_cli_overrides(SimpleNamespace(neon_token=" cli ", usgs_api_key_file=str(key_file)))
    assert (mgr.get_neon_token(), mgr.get_usgs_key()) == ("cli", "from-file")
    assert akm.APIKeyManager().get_neon_token() == "stored"


def test_cli_raw_value_wins_over_file(tmp_path):
    f = tmp_path / "k.txt"
    f.write_text("file")
    assert akm._resolve_cli_value("raw", str(f)) == "raw"
    assert akm._resolve_cli_value("  ", str(f)) == "file"


def test_cli_missing_key_file(mgr, capsys):
    mgr.apply_cli_overrides(SimpleNamespace(neon_token_file="no/such/file.txt"))
    assert mgr.get_neon_token() is None
    assert "key file not found" in capsys.readouterr().out
    mgr.apply_cli_overrides(object())                          # no CLI options at all
    assert mgr.get_usgs_key() is None


def test_settings_folder_fallback(user_root, monkeypatch):
    import GRIME_AI.Save_Utils as su

    def broken(self):
        raise RuntimeError("no settings")

    monkeypatch.setattr(su.Save_Utils, "get_settings_folder", broken)
    assert akm._settings_folder() == user_root / "Settings"
