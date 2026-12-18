

def extract_valid_curtain(pred, y, channel=None, in_cloud=False,
                          cloud_threshold=-1.0, target_transform=None):
    """Yield per-sample (pred_i, target_i) cropped to `raw_W` -> [C, L, raw_W_i].

    pred [B, C, L, N]; y {"value", "raw_W", "channel_names"}. `channel` keeps one channel.
    `in_cloud` (with `channel`): only cells whose normalized target is above `cloud_threshold`,
    flattened to [1, n]. `target_transform.inverse_transform` maps both to physical units.
    """
    target = y["value"]
    raw_w = y["raw_W"]
    channel_names = y.get("channel_names")

    # the in-cloud mask from the normalized target
    target_norm = target

    if target_transform is not None:
        pred = target_transform.inverse_transform(pred, channel_names)
        target = target_transform.inverse_transform(target, channel_names)

    if channel is not None:
        pred = pred[:, channel:channel + 1]
        target = target[:, channel:channel + 1]
        target_norm = target_norm[:, channel:channel + 1]

    if in_cloud and channel is None:
        raise ValueError("extract_valid_curtain: in_cloud=True requires `channel` to be set")

    b = pred.shape[0]

    for i in range(b):
        w = int(raw_w[i])
        if w <= 0:
            continue
        p = pred[i][..., :w]
        t = target[i][..., :w]
        if in_cloud:
            cell_mask = target_norm[i][0, ..., :w] > cloud_threshold  # [L, w]
            if not cell_mask.any():
                continue
            yield p[0][cell_mask].reshape(1, -1), t[0][cell_mask].reshape(1, -1)
        else:
            yield p, t
