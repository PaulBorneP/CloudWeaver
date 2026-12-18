"""Collate keeping the per-sample `channel_names` list as one shared list (checked equal)."""
from torch.utils.data._utils.collate import default_collate


def channel_names_collate(samples):
    names_per_sample = [list(s.pop("channel_names")) for s in samples]
    head = names_per_sample[0]
    for other in names_per_sample[1:]:
        if other != head:
            raise ValueError(
                f"channel_names disagree within a batch: {head} vs {other}. "
                "All samples in a batch must share the same channel layout."
            )
    batch = default_collate(samples)
    batch["channel_names"] = head
    return batch
