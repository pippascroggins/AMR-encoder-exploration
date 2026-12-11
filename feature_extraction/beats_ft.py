"""Fine-tuning options for BEATs (ablation A7), shared by training and feature extraction.

Options
  top1, top2 : the top 1 or 2 transformer layers train; everything else is frozen.
               encoder.layer_norm stays frozen. In BEATs it sits before layer 0 (post-LN
               configuration), so changing it would change the input of every layer.
  lora<R>    : LoRA of rank R (alpha = 2R) on the q/k/v/out projections of all 12 layers.
               All base weights stay frozen.

The relative-position bias is one module shared by every layer (microsoft/unilm beats/backbone.py),
so it stays frozen under every option.

A fine-tuning file (best_beats_ft.pt) is a dict: {"option": str, "state_dict": trainable tensors, ...}.
To use it: load BEATs with feature_extraction.extract_beats.load_beats(), then load_ft(model, path).
"""
import math
import os

import torch
import torch.nn as nn

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")


class LoRALinear(nn.Module):
    """y = base(x) + scale * x A^T B^T, with A (r, in) and B (out, r); B starts at zero."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def parse_option(option):
    if option in ("top1", "top2"):
        return "top", int(option[3:])
    if option.startswith("lora") and option[4:].isdigit():
        return "lora", int(option[4:])
    raise ValueError(f"unknown option {option!r}; use top1, top2 or lora<rank>, e.g. lora8")


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_option(model, option):
    """Set requires_grad for the option. Safe to call on a model that already has LoRA wrappers."""
    kind, k = parse_option(option)
    for p in model.parameters():
        p.requires_grad_(False)
    if kind == "top":
        if not 1 <= k <= len(model.encoder.layers):
            raise ValueError(f"top{k} out of range")
        for layer in model.encoder.layers[-k:]:
            for p in layer.parameters():
                p.requires_grad_(True)
    else:
        for layer in model.encoder.layers:
            att = layer.self_attn
            for name in LORA_TARGETS:
                lin = getattr(att, name)
                if isinstance(lin, LoRALinear):
                    continue
                assert isinstance(lin, nn.Linear), f"{name} is {type(lin).__name__}, expected nn.Linear"
                setattr(att, name, LoRALinear(lin, rank=k, alpha=2 * k))
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
    for n, p in model.named_parameters():          # shared across layers; keep frozen
        if "relative_attention_bias" in n:
            p.requires_grad_(False)
    return count_trainable(model)


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_ft(model, option, path, extra=None):
    atomic_save({"option": option, "state_dict": trainable_state(model), **(extra or {})}, path)


def load_ft(model, path):
    """Apply the option stored in the file, then load its trainable tensors into model."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    apply_option(model, ck["option"])
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    if unexpected:
        raise ValueError(f"{path}: keys not in BEATs, e.g. {unexpected[:3]}")
    return model
