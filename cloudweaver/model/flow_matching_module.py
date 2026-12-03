import contextlib
import copy
import math

import torch
from lightning import LightningModule
from lightning.pytorch.profilers import PassThroughProfiler
from omegaconf import DictConfig, ListConfig
from torchmetrics import MetricCollection

from cloudweaver.model.network.sdpa_backend import enable_cudnn_sdp, sdpa_priority_ctx


def checkpoint_weights(state: dict, weights: str = "ema"):
    """(state_dict, used) for inference: "ema" overlays the checkpoint's EMA on its raw weights
    (falling back to raw for a checkpoint without one; `used` says which), "raw" the trained weights.
    """
    sd = state["state_dict"]
    if weights not in ("ema", "raw"):
        raise ValueError(f"weights={weights!r}: expected 'ema' or 'raw'")
    ema = state.get("ema")
    if weights == "raw" or ema is None:
        return sd, "raw"
    missing = set(ema["state_dict"]) - set(sd)
    if missing:
        raise KeyError(f"EMA entries not in the state_dict: {sorted(missing)[:5]} ...")
    return {**sd, **ema["state_dict"]}, weights


class Module(LightningModule):
    """Conditional flow matching of the CloudSat curtain under a satellite image.

    The denoiser is any module with `forward(z, t, cond, cond_mask) -> x` and a `canvas` (levels,
    along-track), e.g. `CurtainUNet`. Ctor defaults are configs/model/cloudweaver.yaml's.
    """

    def __init__(
        self,
        denoiser,
        conditioner,
        optimizer,
        scheduler=None,
        metrics=None,
        channels=("iwc",),
        P_mean=-0.8,
        P_std=1.0,
        t_eps=5e-2,
        noise_scale=0.7,
        sampling_method="heun",
        num_sampling_steps=3,
        max_val_gen_batches=None,
        eval_seed=0,
        metrics_every_n_epochs=5,
        warmup_steps=1000,
        cudnn_sdp=True,
        inpainting_prob=0.5,
        inp_tau_frac=0.2,
        ema_decay=0.9999,
        last_pass_fp32=False,
    ):
        super().__init__()
        self.optimizer = optimizer
        self.scheduler = scheduler

        # a metric set to null in the config is dropped
        if isinstance(metrics, (dict, DictConfig)):
            metrics = {k: v for k, v in metrics.items() if v is not None}
        if metrics in (None, {}, []):
            metrics = None
        elif isinstance(metrics, (dict, DictConfig)):
            metrics = MetricCollection(dict(metrics))
        elif isinstance(metrics, (list, tuple, ListConfig)):
            metrics = MetricCollection(list(metrics))
        # Sample metrics need an ODE solve per batch: validation / test only, capped to the first
        # `max_val_gen_batches` global batches (None = all).
        self.val_metrics = copy.deepcopy(metrics) if metrics is not None else None
        self.test_metrics = copy.deepcopy(metrics) if metrics is not None else None
        self.max_val_gen_batches = max_val_gen_batches
        # Val/test draws are seeded per sample from (eval_seed, sample_id, stream), so every epoch
        # scores the same draws whatever the GPU count or batching. None = global RNG.
        self.eval_seed = eval_seed
        # val/loss every epoch; sample metrics every `metrics_every_n_epochs` (counted as epoch + 1).
        self.metrics_every_n_epochs = int(metrics_every_n_epochs)
        self._full_val = True
        # linear lr warmup, see `optimizer_step`
        self.warmup_steps = int(warmup_steps)
        # EMA of every parameter (decay capped at (1 + n) / (10 + n) after n updates), swapped in for
        # validation / test and the plot callbacks; `state_dict` keeps the raw weights. None = off.
        self.ema_decay = None if ema_decay is None else float(ema_decay)
        self._ema = None            # list aligned with self.parameters()
        self._ema_updates = 0
        self._ema_backup = None     # raw weights while the EMA is swapped in, else None
        self.denoiser = denoiser
        self.conditioner = conditioner
        # (levels, along-track): the denoiser's canvas, one conditioning token per column
        self.img_size = tuple(denoiser.canvas)
        if int(conditioner.mask_token_len) != self.img_size[1]:
            raise ValueError(f"mask_token_len {conditioner.mask_token_len} != along-track "
                             f"width {self.img_size[1]}")

        # the generated curtain variables (the released model: iwc)
        self.gen_channels = list(channels)
        self.out_channels = len(self.gen_channels)

        self.P_mean = P_mean
        self.P_std = P_std
        self.t_eps = t_eps
        self.noise_scale = noise_scale

        self.method = sampling_method
        self.steps = num_sampling_steps
        # the last ODE pass in fp32 under bf16 autocast (off: the paper is bf16 throughout)
        self.last_pass_fp32 = bool(last_pass_fp32)

        # Inpainting: see `sample_inpainting_mask`; the mask channel is always fed (zeros at val/test).
        if not 0.0 <= inpainting_prob <= 1.0:
            raise ValueError(f"inpainting_prob must be in [0, 1], got {inpainting_prob}")
        self.inpainting_prob = inpainting_prob
        if not inp_tau_frac > 0.0:
            raise ValueError(f"inp_tau_frac must be > 0, got {inp_tau_frac}")
        self.inp_tau_frac = inp_tau_frac

        # cuDNN attention accepts the key mask's additive bias, which FlashAttention rejects
        self.cudnn_sdp = cudnn_sdp
        if cudnn_sdp:
            enable_cudnn_sdp(True)

    def cond_input(self, batch):
        """The conditioner's image input -> [B, C, H, W] (the overpass mask selects tokens instead)."""
        return batch["image"]

    def denoise(self, z, t, cond, m, cond_mask=None):
        """Noisy curtain `z` [B, n_gen, L, N] -> predicted clean curtain.

        `m` [B, 1, 1, N] is the inpainting context mask, appended as an input channel
        (`null_inpainting_mask` when there is no context); `cond_mask` [B, N] is True on real tokens.
        """
        # prefer cuDNN attention (it takes the additive key-padding bias)
        with sdpa_priority_ctx(self.cudnn_sdp):
            return self.denoiser(self._cat_mask(z, m), t, cond, cond_mask)

    def encode_cond(self, batch):
        """Image and overpass mask -> (tokens [B, N, D], key mask [B, N]).

        The tokens are the feature pixels on the overpass, row-major (the curtain's column order),
        zero-padded to `mask_token_len`; the key mask marks the real ones.
        """
        return self.conditioner(self.cond_input(batch), overpass_mask=batch["overpass_mask"])

    def target_channels(self, batch):
        """The generated channels of the batch's curtain -> [B, n_gen, L, N]."""
        names = batch.get("channel_names") or list(self.gen_channels)
        idx = [names.index(c) for c in self.gen_channels]
        return batch["target"][:, idx]

    def _elementwise_loss(self, err):
        """Per-voxel loss of a velocity error: the squared error."""
        return err ** 2

    def _loss_se(self, batch, t, cond=None, ids=None, stream=None):
        """Per-column v-loss at timesteps `t` [B] -> (se [B, N], valid [B, N]).

        The denoiser predicts x; v = (x - z) / (1 - t), so the error is (x_pred - x) / (1 - t).
        `cond` reuses an encoded (tokens, key_mask); `ids` / `stream` seed the noise (`_eval_draw`).
        `valid` marks the scored columns: < raw_W and not given as inpainting context.
        """
        x = self.target_channels(batch)   # [B, n_gen, levels, along_track]
        raw_w = batch["raw_W"]            # [B] valid along-track length per sample
        cond, cond_mask = self.encode_cond(batch) if cond is None else cond

        t_b = t.view(-1, *([1] * (x.ndim - 1)))
        if ids is None:
            e = torch.randn_like(x)
        else:
            e = self._eval_draw(torch.randn, ids, stream, x.shape[1:], x.device, x.dtype)
        e = e * self.noise_scale
        z = t_b * x + (1 - t_b) * e
        # context columns are clean in z; at val/test the mask is all zeros
        m = (self.sample_inpainting_mask(raw_w, x.size(-1), x.device, x.dtype)
             if self.training else self.null_inpainting_mask(x))
        z = m * x + (1 - m) * z
        x_pred = self.denoise(z, t.flatten(), cond, m, cond_mask)

        # v - v_pred = (x - x_pred) / (1 - t)
        el = self._elementwise_loss((x_pred - x) / (1 - t_b).clamp_min(self.t_eps))
        se = el.mean(dim=(1, 2))  # [B, along_track], over channels & levels
        valid = torch.arange(x.size(-1), device=x.device) < raw_w.to(x.device).view(-1, 1)
        # context columns are not scored
        return se, valid & (m.view(x.size(0), -1) == 0)

    def _cat_mask(self, z, m):
        """Append the mask `m` [B, 1, 1, N], expanded over levels -> [B, n_gen + 1, L, N]."""
        return torch.cat((z, m.expand(-1, -1, z.size(-2), -1)), dim=1)

    def null_inpainting_mask(self, z):
        """The no-context mask for a curtain `z` -> [B, 1, 1, N] zeros."""
        return torch.zeros(z.size(0), 1, 1, z.size(-1), device=z.device, dtype=z.dtype)

    def sample_inpainting_mask(self, raw_w, n, device, dtype):
        """Random context mask for a training batch -> [B, 1, 1, N], 1 = given clean.

        With probability `inpainting_prob` a sample gets k = p * raw_W context columns, p ~ Exp(rate
        1 / inp_tau_frac) truncated to [0, 1], drawn uniformly among its valid columns (k <= raw_W - 1,
        so something is left to generate); otherwise none.
        """
        bsz = raw_w.size(0)
        raw_w = raw_w.to(device=device).view(bsz).long().clamp_min(1)

        # inverse CDF of Exp(1/tau) conditioned on p <= 1: F(p) = (1 - e^{-p/tau}) / (1 - e^{-1/tau})
        tau = self.inp_tau_frac
        u = torch.rand(bsz, device=device)
        frac = -tau * torch.log1p(-u * -math.expm1(-1.0 / tau))
        k = (frac * raw_w).long().clamp_(min=0)
        k = torch.minimum(k, raw_w - 1)                                  # [B]

        # k distinct columns per sample: the k lowest random scores, padding scored last
        valid = torch.arange(n, device=device).expand(bsz, n) < raw_w.view(-1, 1)
        scores = torch.rand(bsz, n, device=device).masked_fill(~valid, 2.0)
        rank = scores.argsort(dim=1).argsort(dim=1)                      # [B, n]
        m = (rank < k.view(-1, 1)) & valid

        do_inpaint = torch.rand(bsz, 1, device=device) < self.inpainting_prob
        return (m & do_inpaint).to(dtype).view(bsz, 1, 1, n)

    def fm_loss(self, batch, cond=None, ids=None):
        """Masked v-loss: the mean over the batch's scored columns."""
        t = self.sample_t(batch["target"].size(0), device=self.device, ids=ids)
        se, valid = self._loss_se(batch, t, cond=cond, ids=ids, stream=self._STREAM_NOISE)
        return se[valid].mean()

    def training_step(self, batch, batch_idx):
        loss = self.fm_loss(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 sync_dist=True, batch_size=batch["target"].size(0))
        return loss

    # Seed layout (32 bits): eval_seed 8 | sample_id 20 | stream 4. Stream 3 is unused (kept so
    # the other draws stay the same).
    _STREAM_T, _STREAM_NOISE, _STREAM_GEN = 0, 1, 2
    _SEED_BITS, _ID_BITS, _STREAM_BITS = 8, 20, 4

    def _eval_ids(self, batch):
        """The batch's `sample_id`s when eval draws are seeded, else None."""
        if self.eval_seed is None or "sample_id" not in batch:
            return None
        return batch["sample_id"]

    def _eval_draw(self, fn, ids, stream, shape, device, dtype=torch.float32):
        """`fn(shape)` per sample -> [B, *shape], sample i seeded by (eval_seed, ids[i], stream) alone,
        so a draw does not depend on rank, batch or position.
        """
        seed, ids = int(self.eval_seed), [int(i) for i in ids.tolist()]
        if not 0 <= seed < 2 ** self._SEED_BITS:
            raise ValueError(f"eval_seed must be in [0, {2 ** self._SEED_BITS}), got {seed}")
        if not 0 <= stream < 2 ** self._STREAM_BITS:
            raise ValueError(f"eval stream {stream} out of range")
        if ids and not (0 <= min(ids) and max(ids) < 2 ** self._ID_BITS):
            raise ValueError(f"sample_id must be in [0, {2 ** self._ID_BITS}), got "
                             f"[{min(ids)}, {max(ids)}]")
        base = (seed << (self._ID_BITS + self._STREAM_BITS)) + stream
        out = []
        for i in ids:
            g = torch.Generator(device=device).manual_seed(base + (i << self._STREAM_BITS))
            out.append(fn(tuple(shape), generator=g, device=device, dtype=dtype))
        return torch.stack(out)

    def on_validation_epoch_start(self):
        # swapped out at the end of on_validation_epoch_end, after the callbacks' hooks
        self._ema_swap_in()
        self._full_val = (self.current_epoch + 1) % self.metrics_every_n_epochs == 0

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        # encoded once for the loss and the samples
        with self._profile("val/encode_cond"):
            cond, cond_mask = self.encode_cond(batch)
        ids = self._eval_ids(batch)
        with self._profile("val/loss"):
            loss = self.fm_loss(batch, cond=(cond, cond_mask), ids=ids)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True, batch_size=batch["target"].size(0))
        if not self._full_val:
            return
        if self.val_metrics is not None and self._gen_batch(batch_idx):
            with self._profile("val/generate"):
                pred = self.generate(cond, cond_mask, ids=ids)
            with self._profile("val/metrics_update"):
                self.val_metrics.update(pred, {"value": self.target_channels(batch),
                                               "raw_W": batch["raw_W"],
                                               "channel_names": self.gen_channels})

    @contextlib.contextmanager
    def _profile(self, name):
        """A profiler section, CUDA-synced on exit (only while profiling)."""
        prof = getattr(self._trainer, "profiler", None)
        if prof is None or isinstance(prof, PassThroughProfiler):
            yield
            return
        with prof.profile(name):
            yield
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    def _gen_batch(self, batch_idx):
        """Whether this rank's `batch_idx` is among the first `max_val_gen_batches` global batches."""
        if self.max_val_gen_batches is None:
            return True
        return batch_idx < math.ceil(self.max_val_gen_batches / self.trainer.world_size)

    def on_validation_epoch_end(self):
        try:
            self._log_val_metrics()
        finally:
            self._ema_swap_out()

    def _log_val_metrics(self):
        # nothing accumulated on a loss-only epoch
        if not self._full_val:
            return
        if self.val_metrics is None:
            return
        metrics = self.val_metrics.compute()
        for metric_name, metric_value in metrics.items():
            self.log(
                f"val/{metric_name}",
                metric_value,
                sync_dist=True,
                on_step=False,
                on_epoch=True,
            )
        self.val_metrics.reset()

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        if self.test_metrics is not None and self._gen_batch(batch_idx):
            pred = self.generate(*self.encode_cond(batch), ids=self._eval_ids(batch))
            self.test_metrics.update(pred, {"value": self.target_channels(batch),
                                            "raw_W": batch["raw_W"],
                                            "channel_names": self.gen_channels})

    def on_test_epoch_start(self):
        self._ema_swap_in()

    def on_test_epoch_end(self):
        try:
            self._log_test_metrics()
        finally:
            self._ema_swap_out()

    def _log_test_metrics(self):
        if self.test_metrics is None:
            return
        metrics = self.test_metrics.compute()
        for metric_name, metric_value in metrics.items():
            self.log(
                f"test/{metric_name}",
                metric_value,
                sync_dist=True,
                on_step=False,
                on_epoch=True,
            )
        self.test_metrics.reset()

    # ── EMA ──────────────────────────────────────────────────────────────────────
    # Plain tensors swapped into the live parameters in place, so the compiled denoiser is never
    # copied; DDP ranks hold identical parameters, so their EMAs agree without communication.

    def on_fit_start(self):
        self._ema_init()

    def _ema_init(self):
        if self.ema_decay is not None and self._ema is None:
            self._ema = [p.detach().clone() for p in self.parameters()]
        self._ema_to_device()

    def _ema_to_device(self):
        # a resumed EMA is restored on the CPU before the module moves: follow the parameters
        if self._ema is not None and self._ema[0].device != next(self.parameters()).device:
            self._ema = [e.to(p.device) for e, p in zip(self._ema, self.parameters())]

    @torch.no_grad()
    def _ema_update(self):
        if self.ema_decay is None:
            return
        self._ema_init()
        self._ema_updates += 1
        n = self._ema_updates
        params = [p.detach() for p in self.parameters()]
        decay = min(self.ema_decay, (1 + n) / (10 + n))
        torch._foreach_lerp_(self._ema, params, 1 - decay)

    @torch.no_grad()
    def _ema_swap_in(self):
        """Swap the EMA into the parameters; True if it did."""
        if self._ema is None or self._ema_backup is not None:
            return False
        self._ema_to_device()    # validate / test from a checkpoint never run on_fit_start
        params = [p.detach() for p in self.parameters()]
        self._ema_backup = [p.clone() for p in params]
        torch._foreach_copy_(params, self._ema)
        return True

    @torch.no_grad()
    def _ema_swap_out(self):
        if self._ema_backup is None:
            return
        torch._foreach_copy_([p.detach() for p in self.parameters()], self._ema_backup)
        self._ema_backup = None

    @contextlib.contextmanager
    def ema_weights(self):
        """The EMA weights in the model for the duration (no-op if already in, or no EMA)."""
        swapped = self._ema_swap_in()
        try:
            yield
        finally:
            if swapped:
                self._ema_swap_out()

    def on_save_checkpoint(self, checkpoint):
        if self._ema is None:
            return
        names = [n for n, _ in self.named_parameters()]
        checkpoint["ema"] = {"updates": self._ema_updates,
                             "state_dict": dict(zip(names, self._ema))}
        if self._ema_backup is not None:
            # saved mid-validation: the parameters hold the EMA, the backup the raw weights
            checkpoint["state_dict"].update(zip(names, self._ema_backup))

    def on_load_checkpoint(self, checkpoint):
        if self.ema_decay is None:
            return
        # a checkpoint without an EMA: start it from its weights
        ema = checkpoint.get("ema", {"updates": 0, "state_dict": checkpoint["state_dict"]})
        self._ema = [ema["state_dict"][n].detach().clone().to(p.device)
                     for n, p in self.named_parameters()]
        self._ema_updates = ema["updates"]

    def configure_optimizers(self):
        # MuonAdamW splits Muon/AdamW params by name
        named = getattr(getattr(self.optimizer, "func", self.optimizer), "takes_named_params", False)
        optimizer = self.optimizer(params=self.named_parameters() if named else self.parameters())
        for group in optimizer.param_groups:
            # the warmup's target; saved with the optimizer state, so a resume keeps it.
            group.setdefault("warmup_target_lr", group["lr"])
        if self.scheduler is not None:
            scheduler = self.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """Linear lr warmup over `warmup_steps`, written into the param groups (a LambdaLR would
        overwrite ReduceLROnPlateau's cuts).
        """
        step = self.trainer.global_step
        if step < self.warmup_steps:
            scale = (step + 1) / self.warmup_steps
            for group in getattr(optimizer, "optimizer", optimizer).param_groups:
                group["lr"] = scale * group["warmup_target_lr"]
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self._ema_update()

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None,
                                    gradient_clip_algorithm=None):
        """No clipping: logs `train/grad_norm`; raises if the trainer asks to clip."""
        if gradient_clip_val:
            raise ValueError(f"gradient_clip_val={gradient_clip_val}: the FM module does not "
                             "clip gradients; set trainer.gradient_clip_val=null")
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in self.parameters() if p.grad is not None])
        self.log("train/grad_norm", norm, on_step=True, on_epoch=False)

    def sample_t(self, n: int, device=None, ids=None):
        """Training timesteps t = sigmoid(N(P_mean, P_std)) -> [n]."""
        if ids is not None:
            z = self._eval_draw(torch.randn, ids, self._STREAM_T, (), device)
        else:
            z = torch.randn(n, device=device)
        return torch.sigmoid(z * self.P_std + self.P_mean)

    @torch.no_grad()
    def generate(self, cond, cond_mask, z=None, return_trajectory=False,
                 known=None, known_mask=None, ids=None):
        """Sample curtains by solving the flow ODE from noise (t = 0) to data (t = 1).

        cond, cond_mask: `encode_cond`'s pair (cond_mask None attends to every token).
        z: initial noise (default: a fresh draw, seeded per sample by `ids`).
        known, known_mask: inpainting context, the clean curtain and its [B, 1, 1, N] column mask,
            re-imposed after every step; given together or not at all.
        return_trajectory: also return every step's z.
        """
        if (known is None) != (known_mask is None):
            raise ValueError("generate: `known` and `known_mask` must be given together")
        device = cond.device
        bsz = cond.size(0)
        if z is None:
            shape = (self.out_channels, self.img_size[0], self.img_size[1])
            z = self.noise_scale * (
                torch.randn(bsz, *shape, device=device) if ids is None
                else self._eval_draw(torch.randn, ids, self._STREAM_GEN, shape, device))
        m = (self.null_inpainting_mask(z) if known_mask is None
             else known_mask.to(device=device, dtype=z.dtype))
        if known is not None:
            known = known.to(device=device, dtype=z.dtype)
            z = m * known + (1 - m) * z
        timesteps = self.sampling_grid(device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        trajectory = [z] if return_trajectory else None

        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, cond, m, cond_mask, known)
            # re-impose the context columns after every step
            if known is not None:
                z = m * known + (1 - m) * z
            if return_trajectory:
                trajectory.append(z)
        # Last step: Euler to t = 1 lands on x_hat, so take it directly. In bf16 it leaves clear sky
        # a few 1/512 above the floor, hence the cloud threshold at stored 0.002.
        if self.last_pass_fp32:
            with torch.autocast(device_type=z.device.type, enabled=False):
                z = self._predict_x(z.float(), timesteps[-2], cond.float(), m.float(), cond_mask)
        else:
            z = self._predict_x(z, timesteps[-2], cond, m, cond_mask)
        if known is not None:
            z = m * known + (1 - m) * z
        if return_trajectory:
            trajectory.append(z)
            return z, trajectory
        return z

    def sampling_grid(self, device=None):
        """The `steps + 1` ODE times, uniform from 0 (noise) to 1 (data), float32."""
        t = torch.linspace(0.0, 1.0, self.steps + 1, dtype=torch.float64)
        return t.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def _predict_x(self, z, t, cond, m, cond_mask=None):
        """The clean-curtain prediction at (z, t)."""
        return self.denoise(z, t.flatten(), cond, m, cond_mask)

    @torch.no_grad()
    def _forward_sample(self, z, t, cond, m, cond_mask=None):
        """The ODE velocity (x_hat - z) / (1 - t), unclamped (t < 1 at every call)."""
        x = self._predict_x(z, t, cond, m, cond_mask)
        return (x - z) / (1.0 - t)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, cond, m, cond_mask=None, known=None):
        # `known` unused: `generate` re-imposes the context after the step
        v_pred = self._forward_sample(z, t, cond, m, cond_mask)
        return z + (t_next - t) * v_pred

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, cond, m, cond_mask=None, known=None):
        v_pred_t = self._forward_sample(z, t, cond, m, cond_mask)

        z_next_euler = z + (t_next - t) * v_pred_t
        # the corrector must see the context columns clean too (the predictor moved them)
        if known is not None:
            z_next_euler = m * known + (1 - m) * z_next_euler
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, cond, m, cond_mask)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        return z + (t_next - t) * v_pred
