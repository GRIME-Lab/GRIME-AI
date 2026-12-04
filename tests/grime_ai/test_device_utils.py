#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/device_utils.py: device choice (CUDA, MPS, CPU), per-device helpers and platform information.
CUDA and MPS are simulated, so these run on any machine. Skipped when torch is not installed."""
import pytest

torch = pytest.importorskip("torch")

import GRIME_AI.ml_core.device_utils as du  # noqa: E402


@pytest.fixture
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(du, "mps_available", lambda: False)


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA RTX 4090")


@pytest.fixture
def mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(du, "mps_available", lambda: True)


# ----------------------------------------------------------------------------------------------------------------------
# Device choice
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("setup, kind, name", [("cpu_only", "cpu", None), ("cuda", "cuda", "NVIDIA RTX 4090"),
                                               ("mps", "mps", "Apple Silicon GPU (MPS)")])
def test_device_choice(request, setup, kind, name):
    request.getfixturevalue(setup)
    assert du.get_device_type() == kind
    assert du.get_device() == torch.device(kind)
    assert du.gpu_available() is (kind != "cpu")
    assert du.gpu_name() == name


def test_cuda_name_falls_back(cuda, monkeypatch):
    def fail(i):
        raise RuntimeError("no driver")
    monkeypatch.setattr(torch.cuda, "get_device_name", fail)
    assert du.gpu_name() == "NVIDIA GPU"
    assert du.platform_info()["gpu"] == "NVIDIA GPU"


def test_mps_available_never_raises(monkeypatch):
    class Broken:
        def is_available(self):
            raise RuntimeError("broken")
    monkeypatch.setattr(torch.backends, "mps", Broken())
    assert du.mps_available() is False


def test_mps_fallback_env_set():
    import os
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") is not None


# ----------------------------------------------------------------------------------------------------------------------
# Per-device helpers
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("device, kind", [(torch.device("cuda:1"), "cuda"), (0, "cuda"), ("mps", "mps"),
                                          ("cuda:0", "cuda"), ("cpu", "cpu")])
def test_type_of(device, kind):
    assert du._type_of(device) == kind


def test_type_of_none_uses_current_device(cpu_only):
    assert du._type_of(None) == "cpu"


@pytest.mark.parametrize("device, amp, ultra", [("cuda", True, 0), ("mps", False, "mps"), ("cpu", False, "cpu")])
def test_amp_pin_memory_and_ultralytics(device, amp, ultra):
    assert du.amp_supported(device) is amp
    assert du.pin_memory_supported(device) is amp
    assert du.ultralytics_device(device) == ultra


def test_cpu_helpers_do_nothing(cpu_only):
    du.empty_cache()
    du.synchronize()
    assert du.memory_mb() is None


def test_cuda_helpers_call_cuda(cuda, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 3 * 1024 ** 2)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 5 * 1024 ** 2)
    du.empty_cache("cuda")
    du.synchronize("cuda")
    assert calls == ["empty", "sync"]
    assert du.memory_mb("cuda") == (3.0, 5.0)


def test_helper_errors_are_swallowed(cuda, monkeypatch):
    def fail():
        raise RuntimeError("gone")
    monkeypatch.setattr(torch.cuda, "empty_cache", fail)
    monkeypatch.setattr(torch.cuda, "memory_allocated", fail)
    du.empty_cache("cuda")
    assert du.memory_mb("cuda") is None


def test_manual_seed_all_is_reproducible(cpu_only):
    du.manual_seed_all(7)
    a = torch.rand(3)
    du.manual_seed_all(7)
    assert torch.equal(a, torch.rand(3))


# ----------------------------------------------------------------------------------------------------------------------
# Platform information
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version, edition, expected", [
    ("10.0.22631", "Professional", "Windows 11 Pro (build 10.0.22631)"),
    ("10.0.19045", "Core", "Windows 10 Home (build 10.0.19045)"),
    ("10.0", "", "Windows 10 (build 10.0)"),
])
def test_os_label_windows(monkeypatch, version, edition, expected):
    import platform
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "version", lambda: version)
    monkeypatch.setattr(platform, "release", lambda: "10")
    monkeypatch.setattr(platform, "win32_edition", lambda: edition, raising=False)
    assert du._os_label() == expected


def test_os_label_mac_and_linux(monkeypatch):
    import platform
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: ("14.5", ("", "", ""), ""))
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert du._os_label() == "macOS 14.5 (arm64)"
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "release", lambda: "6.8.0")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert du._os_label() == "Linux 6.8.0 (x86_64)"


def test_platform_info(cpu_only):
    info = du.platform_info(mixed_precision="off (fp32)")
    assert [k for k, _ in du.PLATFORM_LABELS] == list(info)
    assert info["device"] == "CPU" and info["gpu"] == "none"
    assert info["pytorch"] == torch.__version__ and info["mixed_precision"] == "off (fp32)"
    assert du.platform_info()["mixed_precision"] == "N/A"


def test_platform_info_mps(mps):
    info = du.platform_info()
    assert (info["device"], info["gpu"]) == ("MPS", "Apple Silicon GPU (MPS)")
