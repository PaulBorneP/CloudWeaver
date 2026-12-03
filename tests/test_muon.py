"""MuonAdamW: param split, conv flattening, and the warmup / plateau hand-off."""
from functools import partial

import pytest
import torch

from cloudweaver.model.optim import MuonAdamW


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = torch.nn.Conv2d(2, 8, 3, padding=1)
        self.hidden = torch.nn.Conv2d(8, 8, 3, padding=1)
        self.norm = torch.nn.GroupNorm(2, 8)
        self.lin = torch.nn.Linear(8, 16)
        self.conv_out = torch.nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):
        h = self.norm(self.hidden(self.conv_in(x)))
        h = self.lin(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv_out(h)


def _opt(net, **kw):
    return MuonAdamW(net.named_parameters(), adamw_patterns=("conv_in.", "conv_out."), **kw)


def test_split():
    net = _Net()
    opt = _opt(net)
    muon, adamw = (g for g in opt.param_groups)
    assert muon["use_muon"] and not adamw["use_muon"]
    assert {id(p) for p in muon["params"]} == {id(net.hidden.weight), id(net.lin.weight)}
    assert len(adamw["params"]) == len(list(net.parameters())) - 2


def test_unmatched_pattern_raises():
    with pytest.raises(ValueError, match="convv_in"):
        MuonAdamW(_Net().named_parameters(), adamw_patterns=("convv_in.",))


def test_steps_and_decreases_loss():
    torch.manual_seed(0)
    net = _Net()
    opt = _opt(net, lr=1e-2, weight_decay=0.01)
    x, y = torch.randn(4, 2, 6, 6), torch.randn(4, 1, 6, 6)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert losses[-1] < losses[0]
    sd = opt.state_dict()
    opt2 = _opt(net, lr=1e-2)
    opt2.load_state_dict(sd)
    assert opt2.state[net.hidden.weight]["momentum_buffer"].shape == net.hidden.weight.shape


def test_plateau_cuts_both_groups():
    opt = _opt(_Net(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0, factor=0.5)
    sched.step(1.0)
    sched.step(1.0)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([5e-4, 5e-4])


def test_module_passes_named_params():
    from conftest import tiny_module

    m = tiny_module(
        optimizer=partial(MuonAdamW, lr=1e-4, adamw_patterns=("denoiser.conv_in.",)))
    opt = m.configure_optimizers()["optimizer"]
    assert opt.param_groups[0]["use_muon"]
    assert all(g["warmup_target_lr"] == 1e-4 for g in opt.param_groups)


class _RepeatNet(torch.nn.Module):
    """Same-shape weights (batched together), a tall and a wide shape, and a conv."""

    def __init__(self):
        super().__init__()
        self.wide = torch.nn.ModuleList(torch.nn.Linear(24, 8) for _ in range(3))
        self.tall = torch.nn.ModuleList(torch.nn.Linear(8, 24) for _ in range(2))
        self.conv = torch.nn.Conv2d(4, 8, 3)
        self.conv_in = torch.nn.Linear(5, 7)
        self.norm = torch.nn.LayerNorm(8)


def test_batched_step_matches_per_weight_reference():
    """Batched Newton-Schulz + foreach AdamW == the per-weight loop they replaced:
    torch's own 2D `_zeropower_via_newtonschulz` per flattened weight, and
    torch.optim.AdamW on the AdamW group."""
    from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz
    from cloudweaver.model.optim import NS_COEFFICIENTS

    torch.manual_seed(0)
    net = _RepeatNet()
    ref = {n: p.detach().clone() for n, p in net.named_parameters()}
    lr, wd, mom = 1e-2, 0.1, 0.95
    opt = MuonAdamW(net.named_parameters(), lr=lr, weight_decay=wd, momentum=mom,
                    adamw_patterns=("conv_in.",))
    muon_names = {n for n, p in net.named_parameters()
                  if any(p is q for q in opt.param_groups[0]["params"])}
    assert len(muon_names) == 6   # 3 wide + 2 tall linears + the conv
    ref_adamw = [torch.nn.Parameter(ref[n]) for n in ref if n not in muon_names]
    torch_adamw = torch.optim.AdamW(ref_adamw, lr=lr, weight_decay=wd, foreach=False)
    bufs = {n: torch.zeros_like(ref[n]) for n in muon_names}

    for _ in range(3):
        grads = {n: torch.randn_like(p) for n, p in net.named_parameters()}
        for n, p in net.named_parameters():
            p.grad = grads[n].clone()
        opt.step()
        for n in muon_names:
            bufs[n].lerp_(grads[n], 1 - mom)
            u = grads[n].lerp(bufs[n], mom).reshape(len(grads[n]), -1)
            u = _zeropower_via_newtonschulz(u, NS_COEFFICIENTS, 5, 1e-7)
            ref[n].mul_(1 - lr * wd).add_(u.reshape_as(ref[n]).float(),
                                          alpha=-_adjust_lr(lr, "match_rms_adamw", u.shape))
        for p, n in zip(ref_adamw, [n for n in ref if n not in muon_names]):
            p.grad = grads[n].clone()
        torch_adamw.step()

    params = dict(net.named_parameters())
    for n in muon_names:
        # bf16 iteration: bmm and mm may round differently, well under one bf16 ulp of
        # the update (lr * 0.2 * sqrt(24) ~ 1e-2 per element)
        torch.testing.assert_close(params[n], ref[n], atol=1e-4, rtol=0)
    for p, n in zip(ref_adamw, [n for n in ref if n not in muon_names]):
        torch.testing.assert_close(params[n], p, atol=1e-7, rtol=1e-6)
