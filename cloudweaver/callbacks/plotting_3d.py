"""In-training 3D probe on one pinned scene: a curtain sweep (`CurtainProbe`), its holes filled, drawn as
water paths: | scene | 6.2 um | raw sweep | filled |.
"""
import matplotlib.pyplot as plt
import torch

from cloudweaver.callbacks.base import PlotCallback
from cloudweaver.callbacks.pinned import read_by_ids
from cloudweaver.model.curtain_probe import CurtainProbe
from cloudweaver.plotting.scene import draw_scene_cond, draw_wv, scene_bands
from cloudweaver.plotting.style import bounds, label
from cloudweaver.plotting.topview import draw_iwp_map, water_path
from cloudweaver.evaluate.fills import nn_fill
from cloudweaver.utils.tv_inpaint import inpaint_volume


class Plot3DIntegratedCallback(PlotCallback):
    """Args (beyond `PlotCallback`'s and `CurtainProbe`'s):
        sample_id: the scene, by `sample_id`, read from `sample_split` (plotted, never scored).
        fill: "nn" (3D nearest neighbour) or "tv" (TV-L1: tv_lambda, tv_l1, tv_iters).
        sweep: "independent", "sequential", or "auto" (sequential iff the model has the
            inpainting mask channel).
    """

    SWEEPS = ("auto", "independent", "sequential")
    FILLS = ("nn", "tv")

    def __init__(self, sample_id=None, save_dir="plots_3d", stages=("val",), every_n_epochs=1,
                 sample_split="val", gen_batch=256, steps=None, n_curtains=400,
                 curtain_sampler="emptiest", curtain_order="flight", seed=0, channel=None,
                 fill="nn", tv_lambda=1.0, tv_l1=0.1, tv_iters=2000, sweep="auto"):
        super().__init__(save_dir, stages, every_n_epochs)
        if sweep not in self.SWEEPS:
            raise ValueError(f"unknown sweep {sweep!r}; valid: {list(self.SWEEPS)}")
        if fill not in self.FILLS:
            raise ValueError(f"unknown fill {fill!r}; valid: {list(self.FILLS)}")
        if sample_split not in self.STAGES:
            raise ValueError(f"unknown sample_split {sample_split!r}; valid: {list(self.STAGES)}")
        self.probe = CurtainProbe(gen_batch=gen_batch, steps=steps, n_curtains=n_curtains,
                                  curtain_sampler=curtain_sampler, curtain_order=curtain_order,
                                  seed=seed, channel=channel)
        self.sample_id = None if sample_id is None else int(sample_id)
        self.sample_split = sample_split
        self.sweep = sweep
        self.fill = fill
        self.tv_lambda = tv_lambda
        self.tv_l1 = tv_l1
        self.tv_iters = tv_iters
        self._scene = None

    def batch_for(self, trainer, pl_module, stage):
        if self.sample_id is None:
            raise ValueError("Plot3DIntegratedCallback needs a sample_id to render in training")
        if self._scene is None:
            self._scene = read_by_ids(trainer.datamodule, self.sample_split, [self.sample_id],
                                      pl_module.device)
        return self._scene

    def is_sequential(self, model):
        if self.sweep == "auto":
            return model.inpainting_prob > 0
        return self.sweep == "sequential"

    def sweep_volume(self, model, sub_batch):
        """The probe's sweep per `sweep` -> its dict (vol, hits, n_masks, ...)."""
        if self.is_sequential(model):
            return self.probe.sweep_sequential(model, sub_batch, desc="integrated_3d")
        return self.probe.sweep_independent(model, sub_batch)

    def fill_volume(self, vol, hits, name, device=None):
        """Fill the sweep's NaN holes per ``fill`` -> (vol [L, H, W] all finite, label)."""
        if self.fill == "nn":
            filled = nn_fill(torch.from_numpy(vol)[None], torch.from_numpy(hits)[None])[0]
            return filled.numpy(), "3D nearest-neighbour filled"
        filled, iters = inpaint_volume(vol, hits > 0, bounds(name)[0],
                                       lambda_tv=self.tv_lambda, lambda_l1=self.tv_l1,
                                       n_iter=self.tv_iters, device=device)
        return filled, f"Chambolle-Pock TV-L1 filled\n{iters} iters"

    def render(self, trainer, pl_module, batch, stage):
        name = self.probe.channel_name(pl_module)
        image, real_mask = batch["image"][0], batch["overpass_mask"][0]
        out = self.sweep_volume(pl_module, batch)
        vol, hits = out["vol"], out["hits"]
        vol_filled, fill_label = self.fill_volume(vol, hits, name, device=real_mask.device)

        fig, axes = plt.subplots(1, 4, figsize=(3.6 * 4, 3.7), constrained_layout=True)
        axes[0].set_title(f"cond — {draw_scene_cond(axes[0], image, real_mask)}",
                          fontsize=9)
        imw = draw_wv(axes[1], scene_bands(image)[3])
        axes[1].set_title("6.2um water vapour (cold = white)", fontsize=9)
        axes[1].set_xticks([]); axes[1].set_yticks([])
        fig.colorbar(imw, ax=axes[1], fraction=0.046, pad=0.02, label="BT (K)")

        cov = 100.0 * (hits > 0).mean()
        kind = (f"{self.probe.curtain_sampler} "
                f"{'sequential' if self.is_sequential(pl_module) else 'independent'}")
        draw_iwp_map(axes[2], water_path(vol, name),
                     title=f"{out['n_masks']} {kind} curtains\n{cov:.0f}% coverage")
        im = draw_iwp_map(axes[3], water_path(vol_filled, name),
                          title=fill_label)
        fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.02,
                     label="log10 water path (g m$^{-2}$)")

        steps = self.probe.steps if self.probe.steps is not None else pl_module.steps
        fig.suptitle(f"{stage} epoch {trainer.current_epoch} — {label(name)} "
                     f"water path (top view) — {self.sample_split} sample_id {self.sample_id}, "
                     f"seed {self.probe.seed}, {steps} steps", fontsize=11)
        return {f"integrated3d_sample_{self.sample_id}": fig}
