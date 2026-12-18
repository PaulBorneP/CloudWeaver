"""Generated curtains on pinned (or the stage's last) scenes, next to the image and the target:

  * "diversity": samples from several noise seeds;
  * "inpainting": the same noise given 0 %, 25 %, ... of the true columns as context;
  * "trajectory": a GIF of the ODE solve, with each step's x_hat.
"""
import math
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import torch

from cloudweaver.callbacks.base import PlotCallback
from cloudweaver.plotting.anim import fig_to_pil
from cloudweaver.plotting.curtain import add_colorbar, draw_curtain
from cloudweaver.plotting.scene import draw_cond


class GenerateSamplesCallback(PlotCallback):
    # canonical render order; also the set of valid `figures` keys
    FIGURES = ("diversity", "inpainting", "trajectory")

    def __init__(self, save_dir="plots", num_samples=2, n_seeds=9, traj_stride=1,
                 gif_duration=200, band="10.8", gif_channel="iwc",
                 inpaint_fracs=(0.0, 0.25, 0.5, 0.75), seed=0, figures=FIGURES,
                 stages=("val",), every_n_epochs=1, pin_ids=None,
                 sampling_method=None, num_sampling_steps=None):
        super().__init__(save_dir, stages, every_n_epochs, pin_ids)
        # the curtain table and image layout: colour scales, labels, units and the band shown
        self.band = str(band)
        self.num_samples = num_samples
        self.n_seeds = n_seeds
        self.traj_stride = traj_stride
        self.gif_duration = gif_duration
        self.gif_channel = gif_channel
        # inpainting context fractions of raw_W (0 = plain generation)
        self.inpaint_fracs = [float(f) for f in inpaint_fracs]
        self.seed = seed
        unknown = [f for f in figures if f not in self.FIGURES]
        if unknown:
            raise ValueError(f"unknown figures {unknown}; valid: {list(self.FIGURES)}")
        self.figures = [f for f in self.FIGURES if f in set(figures)]
        # this callback's ODE solver (None: the module's)
        if sampling_method not in (None, "euler", "heun"):
            raise ValueError(f"unknown sampling_method {sampling_method!r}; valid: euler, heun")
        self.sampling_method = sampling_method
        self.num_sampling_steps = num_sampling_steps

    def render(self, trainer, pl_module, batch, stage):
        # plot only the channels the model actually generates (e.g. just IWC)
        names = list(pl_module.gen_channels)
        out = {}
        with self._solver(pl_module):
            cond, cond_mask = pl_module.encode_cond(batch)      # [B, N, D], [B, N]
            draw = {"diversity": self._diversity, "inpainting": self._inpainting_panel,
                    "trajectory": self._trajectory_gif}
            for idx in range(min(self.num_samples, cond.shape[0])):
                ctx = dict(pl_module=pl_module, batch=batch, cond=cond[idx:idx + 1],
                           cond_mask=cond_mask[idx:idx + 1], idx=idx, names=names,
                           title=f"{stage} epoch {trainer.current_epoch} — sample {idx}")
                for name in self.figures:
                    out.update(draw[name](**ctx))
        return out

    # -- generation helpers ---------------------------------------------------
    @contextmanager
    def _solver(self, pl_module):
        """This callback's ODE solver swapped into the module for one render (restored after)."""
        saved = pl_module.method, pl_module.steps
        if self.sampling_method is not None:
            pl_module.method = self.sampling_method
        if self.num_sampling_steps is not None:
            pl_module.steps = int(self.num_sampling_steps)
        try:
            yield
        finally:
            pl_module.method, pl_module.steps = saved

    def _noise(self, pl_module, seed):
        g = torch.Generator(device=pl_module.device).manual_seed(int(seed))
        h, w = pl_module.img_size
        return pl_module.noise_scale * torch.randn(1, pl_module.out_channels, h, w,
                                                   generator=g, device=pl_module.device)

    def _gen(self, pl_module, cond, cond_mask, z, **kw):
        """One sample for `cond` [1, N, D], in fp32 (matplotlib has no bfloat16)."""
        out = pl_module.generate(cond, cond_mask, z=z, **kw)
        if isinstance(out, tuple):                      # return_trajectory=True
            sample, traj = out
            return sample.float(), [s.float() for s in traj]
        return out.float()

    def _channel(self, names):
        """The channel the single-variable figures show: `gif_channel`, else the last."""
        ch = names.index(self.gif_channel) if self.gif_channel in names else len(names) - 1
        return ch, names[ch]

    def _cond_panel(self, ax, batch, idx):
        title = draw_cond(ax, batch["image"][idx], batch["overpass_mask"][idx], self.band)
        ax.set_title(f"cond — {title}", fontsize=9)

    def _curtain(self, ax, x, name, w, title=None, height_axis=True):
        return draw_curtain(ax, x, name, raw_w=w, title=title,
                            height_axis=height_axis)

    # -- figures --------------------------------------------------------------
    def _diversity(self, pl_module, batch, cond, cond_mask, idx, names, title):
        """The conditioning and the target, then a grid of `n_seeds` samples."""
        w = int(batch["raw_W"][idx])
        ch, name = self._channel(names)
        gt = pl_module.target_channels(batch)[idx, ch]
        seeds = [self.seed + 100 + s for s in range(self.n_seeds)]
        preds = [self._gen(pl_module, cond, cond_mask, self._noise(pl_module, sd))[0, ch]
                 for sd in seeds]

        ncols = math.ceil(math.sqrt(self.n_seeds))          # near-square seed grid
        nrows = math.ceil(self.n_seeds / ncols)
        fig = plt.figure(figsize=(3 + 2.4 * ncols, max(4.0, 2.0 * nrows)), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 2.4 * ncols])
        gs_ref = gs[0].subgridspec(2, 1, hspace=0.12)
        self._cond_panel(fig.add_subplot(gs_ref[0]), batch, idx)
        ax_t = fig.add_subplot(gs_ref[1])
        ref_im = self._curtain(ax_t, gt, name, w, "Target")
        gs_grid = gs[1].subgridspec(nrows, ncols, hspace=0.1, wspace=0.05)
        for s, (sd, p) in enumerate(zip(seeds, preds)):
            ax = fig.add_subplot(gs_grid[s // ncols, s % ncols])
            self._curtain(ax, p, name, w, f"seed {sd}", height_axis=s % ncols == 0)
        add_colorbar(fig, ref_im, ax_t, name)
        fig.suptitle(f"{title} — seed diversity ({name})", fontsize=10)
        return {f"seeds_sample_{idx}": fig}

    def _context_mask(self, w, n, frac, device, dtype, seed_offset=7):
        """Context mask of round(frac * w) columns -> ([1, 1, 1, n] tensor, [n] bool); a fixed seed, so
        the sets are nested across fractions and stable across epochs.
        """
        g = torch.Generator().manual_seed(int(self.seed) + seed_offset)
        k = min(int(round(frac * w)), max(w - 1, 0))
        cols = torch.randperm(w, generator=g)[:k]
        m = torch.zeros(1, 1, 1, n, device=device, dtype=dtype)
        m[..., cols] = 1.0
        return m, m[0, 0, 0].bool().cpu().numpy()

    def _inpainting_panel(self, pl_module, batch, cond, cond_mask, idx, names, title):
        """Target | ctx 0 % | ctx 25 % | ... per channel, one noise; red ticks mark the given columns."""
        w = int(batch["raw_W"][idx])
        target = pl_module.target_channels(batch)[idx:idx + 1]   # [1, n_gen, levels, along_track]
        z = self._noise(pl_module, self.seed)
        n = target.size(-1)
        columns, titles, masks = [target[0]], ["Target"], [None]
        for frac in self.inpaint_fracs:
            m, m_np = self._context_mask(w, n, frac, target.device, target.dtype)
            columns.append(self._gen(pl_module, cond, cond_mask, z, known=target, known_mask=m)[0])
            titles.append(f"ctx {frac:.0%} (k={int(m_np.sum())})")
            masks.append(m_np)

        n_vars, ncol = len(names), len(columns)
        fig = plt.figure(figsize=(3 + 3 * ncol, 2.4 * n_vars + 1), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 3 * ncol])
        self._cond_panel(fig.add_subplot(gs[0]), batch, idx)
        grid = gs[1].subgridspec(n_vars, ncol, hspace=0.08, wspace=0.05)
        for v, name in enumerate(names):
            im = ax = None
            for c, (col, col_title) in enumerate(zip(columns, titles)):
                ax = fig.add_subplot(grid[v, c])
                im = self._curtain(ax, col[v], name, w, col_title if v == 0 else None,
                                   height_axis=c == 0)
                if masks[c] is not None:
                    xs = np.flatnonzero(masks[c][:w])
                    if xs.size:
                        levels = col.shape[-2]
                        ax.scatter(xs, np.full(xs.shape, levels - 1), s=8, c="red",
                                   marker="|", linewidths=0.4)
                        # scatter autoscales; pin back to the imshow extent
                        ax.set_xlim(-0.5, w - 0.5)
                        ax.set_ylim(levels - 0.5, -0.5)
            add_colorbar(fig, im, ax, name)
        fig.suptitle(f"{title} — inpainting sweep", fontsize=10)
        return {f"inpaint_sample_{idx}": fig}

    def _gif_frame(self, batch, idx, name, gt, sample, w, frame_title, denoised):
        """One frame: conditioning | target | sample at this step | x_hat (fixed size)."""
        curtains = [(gt, "Target"), (sample, frame_title), (denoised, "denoised pred")]
        fig = plt.figure(figsize=(2 + 3 * len(curtains), 3.4), constrained_layout=True)
        gs = fig.add_gridspec(1, 1 + len(curtains), width_ratios=[2] + [3] * len(curtains))
        self._cond_panel(fig.add_subplot(gs[0]), batch, idx)
        for c, (cur, cur_title) in enumerate(curtains):
            draw_curtain(fig.add_subplot(gs[c + 1]), cur, name,
                         raw_w=w, title=cur_title, height_axis=c == 0, aspect="auto")
        frame = fig_to_pil(fig)
        plt.close(fig)
        return frame

    def _trajectory_gif(self, pl_module, batch, cond, cond_mask, idx, names, title):
        w = int(batch["raw_W"][idx])
        ch, name = self._channel(names)
        gt = pl_module.target_channels(batch)[idx, ch]
        z = self._noise(pl_module, self.seed)
        _, traj = self._gen(pl_module, cond, cond_mask, z, return_trajectory=True)
        # x_hat at each trajectory step
        timesteps = pl_module.sampling_grid(pl_module.device)
        frames = []
        for i, step in list(enumerate(traj))[::self.traj_stride]:
            x_hat = pl_module.denoise(step, timesteps[i:i + 1], cond,
                                      pl_module.null_inpainting_mask(step), cond_mask)
            x_hat = x_hat[0, ch].float()
            shown = step[0, ch].float()
            frames.append(self._gif_frame(batch, idx, name, gt, shown, w,
                                          f"sample (step {i})", denoised=x_hat))
        return {f"trajectory_sample_{idx}": frames}
