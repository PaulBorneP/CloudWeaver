"""The base of every plot callback: a subclass implements `render(trainer, pl_module, batch, stage)
-> {key: figure | [PIL frames]}`; the base picks when (`should_render`), which batch (`batch_for`:
the pinned scenes, else the stage's last), the model state (`model_context`), and saves / logs
the result (`log_figure`: `{save_dir}/{stage}/`, plus W&B or TensorBoard).
"""
import os
from contextlib import contextmanager, nullcontext

import matplotlib.pyplot as plt
import torch
from lightning.pytorch.callbacks import Callback

from cloudweaver.callbacks.pinned import read_by_ids
from cloudweaver.plotting.anim import save_gif


class PlotCallback(Callback):
    STAGES = ("train", "val", "test")
    # render under the steps' bf16 autocast
    autocast = True

    def __init__(self, save_dir="plots", stages=("val",), every_n_epochs=1, pin_ids=None):
        super().__init__()
        self.save_dir = save_dir
        # splits to render on (train / val / test)
        unknown = [s for s in stages if s not in self.STAGES]
        if unknown:
            raise ValueError(f"unknown stages {unknown}; valid: {list(self.STAGES)}")
        self.stages = tuple(s for s in self.STAGES if s in set(stages))
        # every Nth epoch counted as epoch + 1 (a multiple of check_val_every_n_epoch); test once
        self.every_n_epochs = int(every_n_epochs)
        # optional {stage: [sample_id]}: fixed scenes, else the stage's last batch
        self.pin_ids = {k: [int(i) for i in v] for k, v in (pin_ids or {}).items()}
        unknown = [s for s in self.pin_ids if s not in self.STAGES]
        if unknown:
            raise ValueError(f"unknown pin_ids stages {unknown}; valid: {list(self.STAGES)}")
        self._last_batch = {}
        self._pinned = {}

    # -- what subclasses implement ------------------------------------------------------
    def render(self, trainer, pl_module, batch, stage):
        """-> {key: matplotlib figure, or a list of PIL frames for a GIF}."""
        raise NotImplementedError

    # -- when ---------------------------------------------------------------------------
    def should_render(self, trainer, stage):
        """Rank zero only, never in the sanity check."""
        if stage not in self.stages or not trainer.is_global_zero or trainer.sanity_checking:
            return False
        return stage == "test" or (trainer.current_epoch + 1) % self.every_n_epochs == 0

    # -- which batch --------------------------------------------------------------------
    def batch_for(self, trainer, pl_module, stage):
        """The pinned scenes of `stage` (read from the dataset: the same every epoch), else the
        stage's last batch.
        """
        if stage in self.pin_ids:
            if stage not in self._pinned:
                self._pinned[stage] = read_by_ids(trainer.datamodule, stage,
                                                  self.pin_ids[stage], pl_module.device)
            return self._pinned[stage]
        return self._last_batch.get(stage)

    def _cache(self, stage, batch):
        if stage in self.stages and stage not in self.pin_ids:
            self._last_batch[stage] = batch

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._cache("train", batch)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        self._cache("val", batch)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        self._cache("test", batch)

    def on_train_epoch_end(self, trainer, pl_module):
        self._run(trainer, pl_module, "train")

    def on_validation_epoch_end(self, trainer, pl_module):
        self._run(trainer, pl_module, "val")

    def on_test_epoch_end(self, trainer, pl_module):
        self._run(trainer, pl_module, "test")

    def _run(self, trainer, pl_module, stage):
        if not self.should_render(trainer, stage):
            return
        batch = self.batch_for(trainer, pl_module, stage)
        if batch is None:
            return
        with self.model_context(pl_module):
            figures = self.render(trainer, pl_module, batch, stage)
        for key, fig in (figures or {}).items():
            self.log_figure(trainer, key, fig, stage)

    # -- in what state ------------------------------------------------------------------
    @contextmanager
    def model_context(self, pl_module):
        """No grad, eval mode (restored after), bf16 autocast as the steps run, and the EMA weights."""
        was_training = pl_module.training
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if self.autocast and pl_module.device.type == "cuda" else nullcontext())
        ema = getattr(pl_module, "ema_weights", nullcontext)()
        pl_module.eval()
        try:
            with torch.no_grad(), autocast, ema:
                yield
        finally:
            pl_module.train(was_training)
            plt.close("all")

    # -- where to -----------------------------------------------------------------------
    def log_figure(self, trainer, key, fig, stage):
        """Save `fig` to `{save_dir}/{stage}/epoch{e:03d}_{key}.png|.gif`, log it, close it."""
        from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

        out_dir = os.path.join(self.save_dir, stage)
        os.makedirs(out_dir, exist_ok=True)
        gif = isinstance(fig, (list, tuple))
        path = os.path.join(out_dir, f"epoch{trainer.current_epoch:03d}_{key}"
                                     f"{'.gif' if gif else '.png'}")
        if gif:
            save_gif(fig, path, getattr(self, "gif_duration", 200))
        else:
            fig.savefig(path, dpi=110, bbox_inches="tight")
        for logger in trainer.loggers or []:
            if isinstance(logger, WandbLogger):
                logger.log_image(key=f"{stage}/{key}", images=[path], step=trainer.global_step)
            elif isinstance(logger, TensorBoardLogger) and not gif:
                logger.experiment.add_figure(f"{stage}/{key}", fig, trainer.global_step)
        if not gif:
            plt.close(fig)
        return path
