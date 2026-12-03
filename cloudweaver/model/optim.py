"""Muon for the hidden weight matrices, AdamW for everything else, as one optimizer."""
from collections import defaultdict

import torch
from torch.optim._muon import _adjust_lr

# torch.optim.Muon's quintic coefficients (maximal slope at zero, see its docstring)
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz(x, steps, eps=1e-7, coefficients=NS_COEFFICIENTS):
    """torch's `_zeropower_via_newtonschulz`, batched over same-shape matrices `x: [G, m, n]`."""
    a, b, c = coefficients
    x = x.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.mT
        update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, update, x, beta=a)
    return x.mT if tall else x


class MuonAdamW(torch.optim.Optimizer):
    """Muon on every >= 2D weight except `adamw_patterns`, AdamW on those, biases and norm gains.

    One optimizer (Lightning, the warmup and ReduceLROnPlateau expect one); conv kernels are
    flattened to [out, in * kh * kw] for Newton-Schulz. Muon updates are scaled to AdamW's RMS
    ("match_rms_adamw"), so both groups share `lr`. Takes `named_parameters()`.
    """

    takes_named_params = True

    def __init__(
        self,
        params,
        lr=1e-4,
        weight_decay=0.0,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
        adamw_lr=None,
        adamw_weight_decay=None,
        betas=(0.9, 0.999),
        eps=1e-8,
        adamw_patterns=(),
    ):
        muon, adamw, matched = [], [], set()
        for name, p in params:
            if not p.requires_grad:
                continue
            hits = {pat for pat in adamw_patterns if pat in name}
            matched |= hits
            (muon if p.ndim >= 2 and not hits else adamw).append(p)
        if unmatched := set(adamw_patterns) - matched:
            raise ValueError(f"adamw_patterns match no parameter: {sorted(unmatched)}")
        groups = [
            dict(params=muon, use_muon=True, lr=lr, weight_decay=weight_decay),
            dict(params=adamw, use_muon=False,
                 lr=lr if adamw_lr is None else adamw_lr,
                 weight_decay=weight_decay if adamw_weight_decay is None else adamw_weight_decay),
        ]
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn, betas=tuple(betas),
                        eps=eps)
        super().__init__([g for g in groups if g["params"]], defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group):
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
        grads = [p.grad for p in params]
        for p in params:
            if "momentum_buffer" not in self.state[p]:
                self.state[p]["momentum_buffer"] = torch.zeros_like(p)
        bufs = [self.state[p]["momentum_buffer"] for p in params]
        torch._foreach_lerp_(bufs, grads, 1 - mom)
        updates = torch._foreach_lerp(grads, bufs, mom) if group["nesterov"] else bufs
        if wd:
            torch._foreach_mul_(params, 1 - lr * wd)
        # one batched Newton-Schulz per weight shape (per weight: ~10k kernel launches)
        by_shape = defaultdict(list)
        for i, p in enumerate(params):
            by_shape[(len(p), p[0].numel())].append(i)
        for shape, idx in by_shape.items():
            ortho = newton_schulz(torch.stack([updates[i].reshape(shape) for i in idx]),
                                  group["ns_steps"])
            ortho = ortho.to(params[idx[0]].dtype, memory_format=torch.contiguous_format)
            torch._foreach_add_([params[i] for i in idx],
                                [o.view_as(params[i]) for i, o in zip(idx, ortho.unbind(0))],
                                alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape))

    def _adamw_step(self, group):
        lr, wd, (b1, b2), eps = group["lr"], group["weight_decay"], group["betas"], group["eps"]
        # foreach over every param at the same step count
        by_step = defaultdict(list)
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            by_step[state["step"]].append(p)
        for t, params in by_step.items():
            grads = [p.grad for p in params]
            exp_avg = [self.state[p]["exp_avg"] for p in params]
            exp_avg_sq = [self.state[p]["exp_avg_sq"] for p in params]
            torch._foreach_lerp_(exp_avg, grads, 1 - b1)
            torch._foreach_mul_(exp_avg_sq, b2)
            torch._foreach_addcmul_(exp_avg_sq, grads, grads, value=1 - b2)
            denom = torch._foreach_div(exp_avg_sq, 1 - b2 ** t)
            torch._foreach_sqrt_(denom)
            torch._foreach_add_(denom, eps)
            if wd:
                torch._foreach_mul_(params, 1 - lr * wd)
            torch._foreach_addcdiv_(params, exp_avg, denom, value=-lr / (1 - b1 ** t))
