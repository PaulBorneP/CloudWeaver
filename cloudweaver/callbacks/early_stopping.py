"""EarlyStopping on a metric that is only logged every N validation epochs."""
from lightning.pytorch.callbacks import EarlyStopping


class EveryNEpochsEarlyStopping(EarlyStopping):
    """EarlyStopping checked only when (epoch + 1) % `every_n_epochs` == 0, for metrics logged every
    N epochs (plain EarlyStopping would re-read their stale value and count it against `patience`).
    """

    def __init__(self, every_n_epochs=1, **kwargs):
        kwargs["check_on_train_epoch_end"] = False
        super().__init__(**kwargs)
        self.every_n_epochs = int(every_n_epochs)

    def _run_early_stopping_check(self, trainer):
        if (trainer.current_epoch + 1) % self.every_n_epochs:
            return
        super()._run_early_stopping_check(trainer)
