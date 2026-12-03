"""EMA of the FM weights: the update, the swap in / out, the checkpoint round trip, and a
CPU `Trainer.fit` showing validation scores the EMA while ModelCheckpoint saves the raw
weights (Lightning runs callback hooks before the module's)."""
from functools import partial

import lightning as L
import torch
from torch.utils.data import DataLoader

from cloudweaver.data.collate import channel_names_collate
from cloudweaver.model.flow_matching_module import Module, checkpoint_weights

from conftest import tiny_module

D, LV, N = 16, 8, 16


class _StubConditioner(torch.nn.Module):
    """Image -> N identical tokens through one Linear: trainable, no padding."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, D)
        self.mask_token_len, self.pos_emb = N, None

    def forward(self, x, overpass_mask=None):
        return self.proj(x.mean((2, 3)))[:, None].expand(-1, N, -1), None


def _module(**kw):
    # lr 0.01: the v-loss's 1/(1-t)^2 weight takes SGD at 0.1 to NaN within 6 steps
    kw = {"ema_decay": None, **kw}
    return tiny_module(_StubConditioner(), levels=LV, width=N,
                       optimizer=partial(torch.optim.SGD, lr=0.01),
                       sampling_method="euler", num_sampling_steps=2,
                       metrics_every_n_epochs=1, **kw)


def _params(m):
    return [p.detach().clone() for p in m.parameters()]


def _nudge(m, by):
    with torch.no_grad():
        for p in m.parameters():
            p.add_(by)


def test_update_follows_decay_and_warmup():
    m = _module(ema_decay=0.9)
    m._ema_init()
    m._ema_updates = 999                                 # past warmup: (1+n)/(10+n) > 0.9
    p0 = _params(m)
    _nudge(m, 1.0)
    m._ema_update()
    for e, a in zip(m._ema, p0):
        torch.testing.assert_close(e, a + 0.1)          # 0.9 * p0 + 0.1 * (p0 + 1)
    w = _module(ema_decay=0.9999)
    w._ema_init()
    p0 = _params(w)
    _nudge(w, 1.0)
    w._ema_update()                                      # n = 1: decay 2/11
    for e, a in zip(w._ema, p0):
        torch.testing.assert_close(e, a + 9 / 11)


def test_swap_restores_raw_weights_and_is_reentrant():
    m = _module(ema_decay=0.9)
    m._ema_init()
    _nudge(m, 1.0)
    raw = _params(m)
    with m.ema_weights():
        assert all(torch.equal(p, e) for p, e in zip(m.parameters(), m._ema))
        with m.ema_weights():                            # nested: stays swapped in
            pass
        assert all(torch.equal(p, e) for p, e in zip(m.parameters(), m._ema))
    assert all(torch.equal(p, r) for p, r in zip(m.parameters(), raw))
    with _module().ema_weights():                        # no EMA: a no-op
        pass


def test_checkpoint_round_trip():
    m = _module(ema_decay=0.9)
    m._ema_init()
    _nudge(m, 1.0)
    m._ema_update()
    raw = _params(m)
    m._ema_swap_in()                                     # saved mid-validation
    ckpt = {"state_dict": m.state_dict()}
    m.on_save_checkpoint(ckpt)
    m._ema_swap_out()
    names = [n for n, _ in m.named_parameters()]
    assert all(torch.equal(ckpt["state_dict"][n], r) for n, r in zip(names, raw))
    assert ckpt["ema"]["updates"] == 1

    m2 = _module(ema_decay=0.9)
    m2.load_state_dict(ckpt["state_dict"])
    m2.on_load_checkpoint(ckpt)
    assert m2._ema_updates == 1
    assert all(torch.equal(a, b) for a, b in zip(m2._ema, m._ema))

    m3 = _module(ema_decay=0.9)                          # a checkpoint from before the EMA
    m3.on_load_checkpoint({"state_dict": ckpt["state_dict"]})
    assert m3._ema_updates == 0
    assert all(torch.equal(a, r) for a, r in zip(m3._ema, raw))


def test_checkpoint_weights_loads_ema_for_inference():
    m = _module(ema_decay=0.9)
    m._ema_init()
    _nudge(m, 1.0)
    m._ema_update()
    ckpt = {"state_dict": m.state_dict()}
    m.on_save_checkpoint(ckpt)

    sd, used = checkpoint_weights(ckpt)                  # default: the EMA
    assert used == "ema"
    m2 = _module()
    m2.load_state_dict(sd)
    assert all(torch.equal(p, e) for p, e in zip(m2.parameters(), m._ema))
    assert set(sd) == set(ckpt["state_dict"])            # buffers kept from the raw dict

    sd, used = checkpoint_weights(ckpt, "raw")
    assert used == "raw" and sd is ckpt["state_dict"]
    sd, used = checkpoint_weights({"state_dict": ckpt["state_dict"]})   # pre-EMA checkpoint
    assert used == "raw"


def _batches(n, bsz=4):
    g = torch.Generator().manual_seed(0)
    return [{"image": torch.randn(2, 4, 4, generator=g), "overpass_mask": torch.ones(4, 4),
             "target": torch.randn(1, LV, N, generator=g), "raw_W": 12,
             "channel_names": ["iwc"], "sample_id": i} for i in range(n * bsz)]


class _Spy(L.Callback):
    """What the weights are when validation runs and when ModelCheckpoint saves."""

    def __init__(self):
        self.val_is_ema, self.raw_at_val_end = [], []

    def on_validation_batch_start(self, trainer, pl_module, *args):
        self.val_is_ema.append(all(torch.equal(p, e) for p, e in
                                   zip(pl_module.parameters(), pl_module._ema)))

    def on_validation_end(self, trainer, pl_module):
        self.raw_at_val_end.append(pl_module._ema_backup is None)


def test_fit_validates_on_ema_and_checkpoints_raw(tmp_path):
    torch.manual_seed(0)
    m = _module(ema_decay=0.5)
    # the collate pops channel_names in place; a real dataset builds fresh samples
    loader = partial(DataLoader, batch_size=4,
                     collate_fn=lambda s: channel_names_collate([dict(x) for x in s]))
    spy = _Spy()
    # unmonitored, saved at on_validation_end every epoch: the hook where an EMA left
    # swapped in would land in state_dict
    ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(dirpath=tmp_path, save_last=True,
                                                  save_on_train_epoch_end=False)
    trainer = L.Trainer(accelerator="cpu", max_epochs=2, logger=False,
                        enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, callbacks=[ckpt_cb, spy])
    trainer.fit(m, loader(_batches(3)), loader(_batches(2)))

    assert spy.val_is_ema and all(spy.val_is_ema)
    assert spy.raw_at_val_end == [True, True]
    assert "val/loss" in trainer.callback_metrics
    ckpt = torch.load(tmp_path / "last.ckpt", weights_only=False)
    assert ckpt["global_step"] == 6                      # saved after the last step
    names = [n for n, _ in m.named_parameters()]
    assert all(torch.equal(ckpt["state_dict"][n], p) for n, p in zip(names, m.parameters()))
    assert ckpt["ema"]["updates"] == 6                   # 3 steps x 2 epochs
    assert all(torch.equal(ckpt["ema"]["state_dict"][n], e) for n, e in zip(names, m._ema))
    assert not all(torch.equal(ckpt["ema"]["state_dict"][n], p)
                   for n, p in zip(names, m.parameters()))


class _StubMetrics:
    """Stands in for the val MetricCollection: records nothing, computes a constant."""

    def __init__(self, value=1.0):
        self.value = value

    def update(self, pred, target):
        pass

    def compute(self):
        return {"mae_phys": torch.tensor(self.value)}

    def reset(self):
        pass


def test_val_loss_and_generation_on_ema(tmp_path):
    """The val loss passes and generation both see the EMA, and the raw weights are back
    in place at the end of validation for ModelCheckpoint."""
    torch.manual_seed(0)
    m = _module(ema_decay=0.5)
    m.val_metrics = _StubMetrics()
    seen = {"loss_ema": [], "gen_ema": []}
    is_ema = lambda: all(torch.equal(p, e) for p, e in zip(m.parameters(), m._ema))
    fm_loss, generate = m.fm_loss, m.generate

    def spy_loss(*a, **k):
        if not m.training:
            seen["loss_ema"].append(is_ema())
        return fm_loss(*a, **k)

    def spy_generate(*a, **k):
        seen["gen_ema"].append(is_ema())
        return generate(*a, **k)

    m.fm_loss, m.generate = spy_loss, spy_generate
    loader = partial(DataLoader, batch_size=4,
                     collate_fn=lambda s: channel_names_collate([dict(x) for x in s]))
    spy = _Spy()
    trainer = L.Trainer(accelerator="cpu", max_epochs=2, logger=False,
                        enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, callbacks=[spy], default_root_dir=tmp_path)
    trainer.fit(m, loader(_batches(3)), loader(_batches(2)))

    assert seen["loss_ema"] and all(seen["loss_ema"])       # 2 val batches x 2 epochs
    assert seen["gen_ema"] and all(seen["gen_ema"])
    assert spy.raw_at_val_end == [True, True]
    assert "val/mae_phys" in trainer.callback_metrics


def test_checkpoint_weights_rejects_extra_ema_names():
    m = _module(ema_decay=0.9)
    m._ema_init()
    ckpt = {"state_dict": m.state_dict()}
    m.on_save_checkpoint(ckpt)
    try:
        checkpoint_weights(ckpt, "ema0.999")
    except ValueError:
        pass
    else:
        raise AssertionError("only 'ema' and 'raw' exist")
