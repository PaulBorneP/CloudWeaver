"""`Module.generate`'s last denoiser pass: in the caller's autocast by default (the paper's
bf16), in fp32 with `last_pass_fp32`."""
import torch
from conftest import D, tiny_module


def test_last_pass_fp32_under_autocast():
    m = tiny_module(sampling_method="euler", num_sampling_steps=3, last_pass_fp32=True).eval()
    seen = []
    denoise = m.denoise

    def spy(z, *args, **kwargs):
        seen.append(torch.is_autocast_enabled("cpu"))
        return denoise(z, *args, **kwargs)

    m.denoise = spy
    cond = torch.randn(1, 16, D)
    mask = torch.ones(1, 16, dtype=torch.bool)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        x = m.generate(cond, mask)
    assert seen[-1] is False and all(seen[:-1])
    assert x.dtype == torch.float32


def test_last_pass_stays_under_autocast_by_default():
    m = tiny_module(sampling_method="euler", num_sampling_steps=3).eval()
    seen = []
    denoise = m.denoise

    def spy(z, *args, **kwargs):
        seen.append(torch.is_autocast_enabled("cpu"))
        return denoise(z, *args, **kwargs)

    m.denoise = spy
    cond = torch.randn(1, 16, D)
    mask = torch.ones(1, 16, dtype=torch.bool)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        m.generate(cond, mask)
    assert all(seen)


def test_compiled_only_under_autocast(monkeypatch):
    calls = []

    class Net(torch.nn.Module):
        canvas = (8, 8)

        def __init__(self, tag="eager"):
            super().__init__()
            self.tag = tag

        def forward(self, z):
            calls.append(self.tag)
            return z

    monkeypatch.setattr(torch, "compile", lambda net, **kw: Net("compiled"))
    from cloudweaver.evaluate.evaluate_fm_3d import CompiledUnderAutocast
    wrapped = CompiledUnderAutocast(Net())
    z = torch.zeros(1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        wrapped(z)
    wrapped(z)
    assert calls == ["compiled", "eager"]
    assert wrapped.canvas == (8, 8)
