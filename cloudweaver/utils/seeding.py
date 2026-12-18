"""Per-draw seeds: one integer per key tuple, e.g. (run seed, sample_id, member) or (eval_seed,
sample_id, stream), so a draw depends on what it is for, never on batching, ranks or order.

`derive_seed` hashes the keys with numpy's `SeedSequence` (the same integer on every platform)
to 32 bits: the CPU torch generator only uses the low 32 bits of its seed. The draws made from it
(`torch.randn` on a seeded generator) are repeatable on one device type and torch version; CPU
and CUDA, or two GPU models, can draw different numbers from the same seed.
"""
import numpy as np
import torch


def derive_seed(*keys):
    """Non-negative integer keys -> one 32-bit seed."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def seeded_draws(seeds, shape, device, dtype=torch.float32, fn=torch.randn):
    """`fn(shape)` (torch.randn / torch.rand) from a generator per seed -> [len(seeds), *shape]."""
    return torch.stack([fn(tuple(shape), generator=torch.Generator(device=device).manual_seed(s),
                           device=device, dtype=dtype) for s in seeds])
