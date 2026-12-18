"""The FM plot callbacks render end to end on CPU and write through `PlotCallback.log_figure`
with no logger: every figure each one has, on the tiny module."""
import types

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

from cloudweaver.callbacks.flow_matching import GenerateSamplesCallback  # noqa: E402
from cloudweaver.callbacks.plotting_3d import Plot3DIntegratedCallback  # noqa: E402

from test_sequential_batched import D, G, L, N, _module  # noqa: E402


def _trainer(epoch=0):
    return types.SimpleNamespace(current_epoch=epoch, global_step=7, loggers=[],
                                 is_global_zero=True, sanity_checking=False, datamodule=None)


def _batch(B=2):
    g = torch.Generator().manual_seed(0)
    mask = torch.zeros(B, G, G)
    mask[:, torch.arange(G), torch.arange(G)] = 1.0           # a diagonal track
    target = torch.where(torch.rand(B, 1, L, N, generator=g) > 0.5,
                         torch.rand(B, 1, L, N, generator=g), torch.full((B, 1, L, N), -1.0))
    return {"image": torch.rand(B, D, G, G, generator=g) * 2 - 1, "overpass_mask": mask,
            "target": target, "raw_W": torch.full((B,), G), "channel_names": ["iwc"],
            "sample_id": torch.arange(B) + 100}


def _files(tmp_path):
    return sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.*"))


def test_generate_samples_every_figure(tmp_path):
    model = _module()
    cb = GenerateSamplesCallback(save_dir=str(tmp_path), num_samples=1, n_seeds=2,
                                 inpaint_fracs=(0.0, 0.5), stages=("val",))
    cb._cache("val", _batch())
    cb._run(_trainer(), model, "val")
    assert _files(tmp_path) == ["val/epoch000_inpaint_sample_0.png",
                                "val/epoch000_seeds_sample_0.png",
                                "val/epoch000_trajectory_sample_0.gif"]
    assert not model.training                      # restored to what it was (eval)


def test_generate_samples_restores_train_mode_and_solver(tmp_path):
    model = _module().train()
    cb = GenerateSamplesCallback(save_dir=str(tmp_path), num_samples=1, figures=("diversity",),
                                 n_seeds=1, sampling_method="heun", num_sampling_steps=2)
    cb._cache("val", _batch())
    cb._run(_trainer(), model, "val")
    assert model.training
    assert (model.method, model.steps) == ("euler", 3)


def test_generate_samples_cadence(tmp_path):
    cb = GenerateSamplesCallback(save_dir=str(tmp_path), figures=("diversity",), n_seeds=1,
                                 every_n_epochs=2)
    cb._cache("val", _batch())
    cb._run(_trainer(epoch=0), _module(), "val")    # (0 + 1) % 2 != 0: skipped
    assert _files(tmp_path) == []


@pytest.mark.parametrize("sweep", ["independent", "sequential"])
def test_integrated_3d(tmp_path, sweep):
    cb = Plot3DIntegratedCallback(sample_id=100, save_dir=str(tmp_path), n_curtains=3, gen_batch=2,
                                  sweep=sweep)
    cb._scene = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in _batch().items()}
    cb._run(_trainer(), _module(), "val")
    assert _files(tmp_path) == ["val/epoch000_integrated3d_sample_100.png"]
