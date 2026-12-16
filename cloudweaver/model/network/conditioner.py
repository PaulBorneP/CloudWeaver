import torch
import torch.nn as nn


class Conditioner(nn.Module):
    """Image -> cross-attention tokens on the overpass.

    image [B, C, H, W] -> backbone -> features [B, D, H, W] -> the pixels on the overpass,
    row-major, zero-padded to `mask_token_len` -> (tokens [B, mask_token_len, D], key_mask).
    The tokens carry no position: the denoiser's RoPE puts token k at canvas column k.
    """

    def __init__(self, backbone, embed_dim, grid_h, grid_w, mask_token_len, rot90=True):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.grid_size = (grid_h, grid_w)
        # training augmentation: the image rotated by k * 90 deg before the backbone and the features
        # rotated back, so token selection and the target never see it (square grids only)
        if rot90 and grid_h != grid_w:
            raise ValueError(f"rot90 needs a square grid, got {self.grid_size}")
        self.rot90 = rot90
        # fixed token count = the curtain's along-track width (both from `cs_pad_length`)
        self.mask_token_len = mask_token_len

    def _keep(self, on):
        """[B, mask_token_len] bool: slot i is real iff i < min(on.sum(), mask_token_len)."""
        L = self.mask_token_len
        lengths = on.sum(dim=1).clamp(max=L)                                 # [B]
        ar = torch.arange(L, device=on.device)
        return ar.unsqueeze(0) < lengths.unsqueeze(1)                        # [B, L] bool

    def _select_pad(self, tokens, on):
        """Gather the `on`-flagged tokens [B, P, D] per sample, row-major, zero-padded or truncated to
        `mask_token_len` (one gather, no per-sample host sync).
        """
        D = tokens.shape[-1]
        order = self._row_major_order(on, self.mask_token_len)                # [B, L]
        out = torch.gather(tokens, 1, order.unsqueeze(-1).expand(-1, -1, D))
        # rows with fewer than L tokens gathered junk into the tail
        keep = self._keep(on).unsqueeze(-1)                                   # [B, L, 1]
        return out * keep.to(tokens.dtype)

    @staticmethod
    def _row_major_order(on, mask_token_len):
        """Indices of the `on` columns, row-major, packed to the front -> [B, mask_token_len]."""
        return (~on).to(torch.uint8).argsort(dim=1, stable=True)[:, :mask_token_len]

    @staticmethod
    def _rot90_grouped(x, k):
        """Rotate each x[b] by k[b] quarter-turns (grouped by k: 3 launches, not B)."""
        out = x.clone()
        for kk in (1, 2, 3):
            sel = k == kk
            out[sel] = torch.rot90(x[sel], kk, dims=(2, 3))
        return out

    def features(self, x):
        """Backbone features [B, D, H, W] in `x`'s frame (the rot90 augmentation applied and undone in
        training). The curtain sweeps run this once and re-select tokens per curtain.
        """
        rot = self.training and self.rot90
        if rot:
            k = torch.randint(0, 4, (x.shape[0],), device=x.device)
            x = self._rot90_grouped(x, k)
        feat = self.backbone(x)
        if rot:
            feat = self._rot90_grouped(feat, (-k) % 4)
        return feat

    def select_tokens(self, feat, overpass_mask):
        """Flattened features `feat` [B, H*W, D] -> (tokens [B, mask_token_len, D], key_mask).

        The key mask is required: a zero padding token still gets a logit of 0 and takes softmax mass,
        attenuating the attention by S_real / (S_real + n_pad), which varies per sample.
        """
        if overpass_mask.dim() == 3:
            overpass_mask = overpass_mask.unsqueeze(1)      # [B, 1, H, W]
        m = overpass_mask.float()                                      # [B, 1, H, W]
        # the mask indexes the backbone grid directly: it must match it
        assert m.shape[-2:] == self.grid_size, \
            f"overpass mask {tuple(m.shape[-2:])} != backbone grid {self.grid_size}"
        on = m.flatten(2).squeeze(1) > 0                               # [B, H'*W']
        assert feat.shape[1] == on.shape[1], \
            f"{feat.shape[1]} feature tokens != {on.shape[1]} mask cells"
        return self._select_pad(feat, on), self._keep(on)

    def gather_at_index(self, feat, overpass_index):
        """Exact token gather from flattened features `feat` [B, H*W, D] at flat pixel
        indices `overpass_index` [B, L] (`row * W + col`, -1 for padding) -> (tokens, key_mask).

        Used by flight-order 3D sweeps so token k pairs with the k-th pixel along the track
        without row-major reordering.
        """
        L = self.mask_token_len
        idx = overpass_index[:, :L]
        key_mask = idx >= 0
        tokens = torch.gather(
            feat, 1, idx.clamp_min(0).unsqueeze(-1).expand(-1, -1, feat.shape[-1])
        )
        return tokens * key_mask.unsqueeze(-1).to(tokens.dtype), key_mask

    def forward(self, x, overpass_mask):
        """x [B, C, H, W], overpass_mask [B, H, W] -> (tokens [B, mask_token_len, D], key_mask)."""
        feat = self.features(x)  # [B, D, H', W']
        B, D, H, W = feat.shape
        assert D == self.embed_dim, f"backbone output dim {D} != embed_dim {self.embed_dim}"
        assert (H, W) == self.grid_size, f"backbone grid {(H, W)} != configured grid {self.grid_size}"
        feat = feat.flatten(2).transpose(1, 2)  # [B, H'*W', embed_dim]
        return self.select_tokens(feat, overpass_mask)
