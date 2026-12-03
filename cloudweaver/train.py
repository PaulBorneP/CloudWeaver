import os
os.environ.setdefault("HYDRA_FULL_ERROR", "1")

import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", ".env"],
    pythonpath=True,
    dotenv=True,
)
_HYDRA_PARAMS = {
    "version_base": "1.3",
    "config_path": str(root / "configs"),
    "config_name": "train.yaml",
}

from cloudweaver import utils
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.loggers import Logger
from lightning import Callback, LightningDataModule, LightningModule, Trainer
import torch
import lightning as L
import hydra
from typing import List, Optional, Tuple


OmegaConf.register_new_resolver("eval", eval)


log = utils.get_pylogger(__name__)


def apply_backends(backends: dict) -> None:
    """Process-wide GPU knobs from `cfg.backends` (configs/hardware/)."""
    # per GPU type (configs/hardware/): TF32 is a ~9x fp32-matmul slowdown on MI300A
    torch.set_float32_matmul_precision(backends.get("matmul_precision", "high"))
    # fixed input shapes: let cuDNN autotune once
    torch.backends.cudnn.benchmark = backends.get("cudnn_benchmark", True)
    torch.backends.cudnn.deterministic = backends.get("cudnn_deterministic", False)
    # MI300A: "cublas" (rocBLAS); hipBLASLt costs ~0.5 s of host time per backward GEMM
    if backends.get("blas_library"):
        torch.backends.cuda.preferred_blas_library(backends["blas_library"])
    # MI300A: false (the compiled ROCm flash-attention backward fails a stride check)
    torch.backends.cuda.enable_flash_sdp(backends.get("flash_sdp", True))
    # MI300A: true (hipBLASLt's bias-epilogue GEMM); read once, at the first GPU addmm
    if backends.get("disable_addmm_lt"):
        os.environ["DISABLE_ADDMM_CUDA_LT"] = "1"
    # false: inductor keeps compiled convs in their layout; null: its default
    if backends.get("inductor_layout_opt") is not None:
        import torch._inductor.config as inductor_config
        inductor_config.layout_optimization = bool(backends["inductor_layout_opt"])


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[dict, dict]:
    """Train (and optionally test with the best checkpoint) -> (metrics, instantiated objects)."""
    apply_backends(cfg.get("backends") or {})

    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model.instance._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model.instance)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(
        cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("compile"):
        # compile in place (state_dict keys unchanged): the denoiser and the conditioner's backbone
        # (not the whole conditioner: the rot90 augmentation has data-dependent shapes)
        log.info("Compiling the denoiser and the conditioner backbone")
        model.denoiser.compile()
        model.conditioner.backbone.compile()

    if cfg.get("train"):
        import time
        log.info("Starting training!")
        t_setup = time.perf_counter()
        datamodule.setup()
        log.info(f"datamodule.setup() completed in {time.perf_counter() - t_setup:.1f}s")

    trainer.fit(model=model, datamodule=datamodule,
                ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        # two ModelCheckpoints: test with the monitored one's best
        monitored = [cb for cb in trainer.checkpoint_callbacks
                     if getattr(cb, "monitor", None) is not None]
        best_cb = monitored[0] if monitored else trainer.checkpoint_callback
        ckpt_path = getattr(best_cb, "best_model_path", "")
        if not ckpt_path:
            log.warning(
                "Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(**_HYDRA_PARAMS)
def main(cfg: DictConfig) -> Optional[float]:
    if cfg.get("print_config"):
        utils.print_config_tree(cfg, resolve=True, save_to_file=True)

    metric_dict, _ = train(cfg)

    metric_value = utils.get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    return metric_value


if __name__ == "__main__":
    main()
