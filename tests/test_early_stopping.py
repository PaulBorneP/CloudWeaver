"""EveryNEpochsEarlyStopping counts only the epochs its metric is logged on. Lightning's
EarlyStopping re-reads the stale value on the epochs in between (callback_metrics is
never cleared during a fit) and stops early."""
import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping
from torch.utils.data import DataLoader

from cloudweaver.callbacks.early_stopping import EveryNEpochsEarlyStopping


class _Every2(L.LightningModule):
    """Logs a constant val/mae only on odd epochs ((epoch + 1) % 2 == 0)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch, _):
        return (self.w - 1).square().sum()

    def validation_step(self, batch, _):
        pass

    def on_validation_epoch_end(self):
        if (self.current_epoch + 1) % 2 == 0:
            self.log("val/mae", 1.0)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _stop_epoch(callback):
    data = DataLoader(torch.zeros(2, 1), batch_size=2)
    trainer = L.Trainer(accelerator="cpu", max_epochs=20, logger=False,
                        enable_progress_bar=False, enable_model_summary=False,
                        enable_checkpointing=False, num_sanity_val_steps=0,
                        callbacks=[callback])
    trainer.fit(_Every2(), data, data)
    return trainer.current_epoch


def test_patience_counts_metric_epochs_only():
    # best at epoch 1, no improvement at 3, 5, 7 -> stops after epoch 7
    assert _stop_epoch(EveryNEpochsEarlyStopping(
        every_n_epochs=2, monitor="val/mae", mode="min", patience=3)) == 8
    # the stale value counts on epochs 2, 3, 4 -> stops after epoch 4
    assert _stop_epoch(EarlyStopping(monitor="val/mae", mode="min", patience=3,
                                     strict=False)) == 5
