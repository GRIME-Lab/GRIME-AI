#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/lora_wrapper.py: wrapping a model with LoRA adapters, the LoRA-only optimizer, the saved LoRA settings, and
saving and reloading adapters.

The model is a small attention-style block with query, key, value and classifier layers, the module names SegFormer
uses, so no model download is needed. Skipped when torch or peft is not installed.
"""
import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from torch import nn  # noqa: E402

from GRIME_AI.ml_core.lora_wrapper import GeneralLoRAWrapper  # noqa: E402


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 8)
        self.key = nn.Linear(8, 8)
        self.value = nn.Linear(8, 8)
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        return self.classifier(self.query(x) + self.key(x) + self.value(x))


def fresh_block(seed=0):
    torch.manual_seed(seed)
    return Block()


def wrapper(**kw):
    kw.setdefault("target_modules", ["query", "value"])
    kw.setdefault("modules_to_save", ["classifier"])
    return GeneralLoRAWrapper(r=4, alpha=8, dropout=0.0, **kw)


def test_defaults():
    w = GeneralLoRAWrapper()
    assert (w.r, w.alpha, w.dropout, w.bias) == (8, 16, 0.1, "none")
    assert w.target_modules == [] and w.modules_to_save == [] and w._peft_model is None


def test_to_dict_rebuilds_the_same_lora_config():
    d = wrapper().to_dict()
    assert d == {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "bias": "none",
                 "target_modules": ["query", "value"], "modules_to_save": ["classifier"]}
    cfg = peft.LoraConfig(**d)
    assert (cfg.r, cfg.lora_alpha) == (4, 8) and set(cfg.target_modules) == {"query", "value"}


def test_apply_freezes_base_and_trains_adapters():
    w = wrapper()
    model = w.apply(fresh_block(), device="cpu")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n or "classifier" in n for n in trainable)
    assert not any("key" in n for n in trainable)
    assert any("query.lora_A" in n for n in trainable) and any("value.lora_B" in n for n in trainable)
    assert model(torch.zeros(3, 8)).shape == (3, 2)


def test_apply_uses_detected_device(monkeypatch):
    import GRIME_AI.ml_core.device_utils as du
    monkeypatch.setattr(du, "get_device", lambda: torch.device("cpu"))
    model = wrapper().apply(fresh_block())
    assert next(model.parameters()).device.type == "cpu"


def test_optimizer_covers_only_trainable_parameters():
    w = wrapper()
    model = w.apply(fresh_block(), device="cpu")
    opt = w.configure_optimizer(lr=1e-3, weight_decay=0.01)
    params = [p for g in opt.param_groups for p in g["params"]]
    assert isinstance(opt, torch.optim.AdamW)
    assert len(params) == sum(1 for p in model.parameters() if p.requires_grad)
    assert opt.param_groups[0]["lr"] == 1e-3 and opt.param_groups[0]["weight_decay"] == 0.01


def test_training_step_changes_only_adapters():
    w = wrapper()
    model = w.apply(fresh_block(), device="cpu")
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    opt = w.configure_optimizer(lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        loss = model(torch.ones(4, 8)).pow(2).mean()
        loss.backward()
        opt.step()
    assert all(torch.equal(frozen[n], p) for n, p in model.named_parameters() if n in frozen)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert any(p.abs().sum() > 0 for p in lora_b)


def test_calls_before_apply_raise():
    w = wrapper()
    with pytest.raises(RuntimeError, match="Call apply"):
        w.configure_optimizer(lr=1e-3)
    with pytest.raises(RuntimeError, match="No LoRA-wrapped model"):
        w.save_adapters("anywhere")


def test_save_and_load_adapters_round_trip(tmp_path):
    w = wrapper()
    model = w.apply(fresh_block(), device="cpu")
    opt = w.configure_optimizer(lr=0.1)
    opt.zero_grad()
    model(torch.ones(2, 8)).sum().backward()
    opt.step()
    x = torch.randn(5, 8)
    expected = model(x).detach()
    w.save_adapters(str(tmp_path / "adapters"))
    assert (tmp_path / "adapters" / "adapter_config.json").is_file()

    loader = wrapper()
    reloaded = loader.load_adapters(fresh_block(), str(tmp_path / "adapters"), device="cpu")
    assert loader._peft_model is reloaded
    assert torch.allclose(reloaded(x), expected, atol=1e-6)


def test_load_adapters_uses_detected_device(tmp_path, monkeypatch):
    import GRIME_AI.ml_core.device_utils as du
    w = wrapper()
    w.apply(fresh_block(), device="cpu")
    w.save_adapters(str(tmp_path))
    monkeypatch.setattr(du, "get_device", lambda: torch.device("cpu"))
    assert next(wrapper().load_adapters(fresh_block(), str(tmp_path)).parameters()).device.type == "cpu"
