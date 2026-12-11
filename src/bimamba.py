"""Bidirectional Mamba encoder: drop-in replacement for the temporal
TransformerEncoder in qd_detr_transformer.py (same inputs, same outputs)."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from mambapy.mamba import MambaBlock, MambaConfig


def reverse_valid(x, lengths):
    """Flip only the real frames of each sample (B, L, D); padding stays at the end."""
    B, L, _ = x.shape
    ar = torch.arange(L, device=x.device).expand(B, L)
    idx = torch.where(ar < lengths[:, None], lengths[:, None] - 1 - ar, ar)
    return x.gather(1, idx.unsqueeze(-1).expand_as(x))


class BiMambaBlock(nn.Module):
    """Forward Mamba + backward Mamba (separate weights) -> merge -> residual + LayerNorm.
    Post-norm, like the baseline TransformerEncoderLayer (normalize_before=False)."""

    def __init__(self, d, d_state=16, merge='concat', dropout=0.1):
        super().__init__()
        cfg = MambaConfig(d_model=d, n_layers=1, d_state=d_state)
        self.fwd = MambaBlock(cfg)  # the Mamba mixer only; residual + norm are done here
        self.bwd = MambaBlock(cfg)
        if merge not in ('concat', 'sum'):
            raise ValueError(f"merge must be 'concat' or 'sum', got {merge!r}")
        self.merge = merge
        self.proj = nn.Linear(2 * d, d) if merge == 'concat' else None
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad):  # x: (B, L, D); pad: (B, L), True = padding
        keep = (~pad).unsqueeze(-1).to(x.dtype)
        x = x * keep
        lengths = (~pad).sum(1)
        f = self.fwd(x)
        b = reverse_valid(self.bwd(reverse_valid(x, lengths)), lengths)
        y = self.proj(torch.cat([f, b], dim=-1)) if self.merge == 'concat' else f + b
        return self.norm(x + self.drop(y)) * keep


class BiMambaEncoder(nn.Module):
    """Same call signature as TransformerEncoder:
    src (L, B, D) sequence-first, src_key_padding_mask (B, L) with True = padding,
    pos (L, B, D). Returns (L, B, D).

    chunk_size: during training, run the batch through the encoder in chunks of this
    many samples with gradient checkpointing. The math is identical to running the
    whole batch at once, but peak GPU memory scales with chunk_size instead of the
    batch size (mambapy's scan stores a B x L x 2D x d_state tensor). 0 = off."""

    def __init__(self, d, n_layers=2, d_state=16, merge='concat', dropout=0.1, add_pos=True,
                 chunk_size=0):
        super().__init__()
        self.chunk_size = chunk_size
        self.layers = nn.ModuleList(
            BiMambaBlock(d, d_state=d_state, merge=merge, dropout=dropout) for _ in range(n_layers))
        self.add_pos = add_pos
        self._checked_mask = False

    def forward(self, src, mask=None, src_key_padding_mask=None, pos=None, **kwargs):
        pad = src_key_padding_mask
        if pad is None:
            pad = torch.zeros(src.shape[1], src.shape[0], dtype=torch.bool, device=src.device)
        if not self._checked_mask:
            # reverse_valid assumes padding only at the END of each sequence
            assert (pad.long().diff(dim=1) >= 0).all(), "padding is not a suffix; reverse_valid would be wrong"
            self._checked_mask = True
        x = src + pos if (self.add_pos and pos is not None) else src
        x = x.transpose(0, 1)  # (B, L, D)
        B, c = x.shape[0], self.chunk_size
        for layer in self.layers:
            if c and B > c and torch.is_grad_enabled():
                # one layer, one chunk at a time: peak memory ~ chunk_size, independent of n_layers
                x = torch.cat([checkpoint(layer, x[i:i + c], pad[i:i + c], use_reentrant=False)
                               for i in range(0, B, c)], dim=0)
            elif c and B > c:
                # inference (no backward pass): plain chunking is enough
                x = torch.cat([layer(x[i:i + c], pad[i:i + c]) for i in range(0, B, c)], dim=0)
            else:
                x = layer(x, pad)
        return x.transpose(0, 1)  # (L, B, D)