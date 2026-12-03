"""LR warmup in `Module.optimizer_step` and the loss-only validation epochs."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from conftest import tiny_module


def _module(warmup_steps=4, metrics_every_n_epochs=10):
    m = tiny_module(optimizer=partial(torch.optim.SGD, lr=0.1),
                    warmup_steps=warmup_steps, metrics_every_n_epochs=metrics_every_n_epochs)
    return m, m.configure_optimizers()["optimizer"]


def _step(m, opt, global_step):
    m._trainer = SimpleNamespace(global_step=global_step)
    m.optimizer_step(0, 0, opt, lambda: None)
    return opt.param_groups[0]["lr"]


def test_warmup_is_linear_then_hands_over():
    m, opt = _module(warmup_steps=4)
    assert [_step(m, opt, s) for s in range(4)] == pytest.approx([0.025, 0.05, 0.075, 0.1])
    # a plateau cut after warmup must stick
    opt.param_groups[0]["lr"] = 0.05
    assert _step(m, opt, 4) == 0.05 and _step(m, opt, 100) == 0.05


def test_no_warmup_leaves_lr_alone():
    m, opt = _module(warmup_steps=0)
    assert _step(m, opt, 0) == 0.1


@pytest.mark.parametrize("epoch, full", [(0, False), (8, False), (9, True), (19, True)])
def test_full_validation_every_n_epochs(epoch, full):
    m, _ = _module(metrics_every_n_epochs=10)
    m._trainer = SimpleNamespace(current_epoch=epoch)
    m.on_validation_epoch_start()
    assert m._full_val is full
