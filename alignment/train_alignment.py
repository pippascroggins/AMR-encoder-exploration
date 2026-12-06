"""Train Wav2CLIP-style alignment heads that map frozen BEATs audio frames and frozen T5
caption embeddings into one shared space, with a symmetric InfoNCE loss on Clotho.

Inputs (made by notebooks/day2b_clotho_features_gpu.ipynb), in --feat_dir:
  clotho_<split>_beats.npz : frames (sum T, 768), offsets (N+1,), names (N,)
  clotho_<split>_t5.npz    : t5_mean (N, 5, 768), names (N,), captions (N, 5)
  for split in development / validation / evaluation

Design (see the Experiment Plan, section 3):
  * Audio frames are L2-normalized per frame first, as src/dataset.py does for the network.
  * Audio head runs on EACH 1 s frame, then the frames are mean-pooled and L2-normalized.
    Because training projects frames before pooling, applying the head frame by frame to
    CASTELLA later matches what it was trained on.
  * Text head is linear on the mean T5 vector (= the mean of projected tokens, which is what
    the network sees, since src/dataset.py averages the T5 tokens).
  * Crop augmentation: during training, each clip keeps a random contiguous run of >= 3
    frames, so the head also learns moment-sized spans, not just whole clips.
  * Model selection: early stopping on text-to-audio mAP@10 on the validation split.
    Final numbers are reported on the evaluation split.

Examples:
  # one run
  python alignment/train_alignment.py --feat_dir ~/amr-results/clotho_feats --out_dir results/alignment
  # quick smoke test (about 1 min)
  python alignment/train_alignment.py --feat_dir ~/amr-results/clotho_feats --out_dir /tmp/align_smoke --epochs 2
  # the 8-run sweep: dim {256, 512} x temperature {fixed 0.05, learnable} x crop {on, off}
  python alignment/train_alignment.py --feat_dir ~/amr-results/clotho_feats --out_dir results/alignment --sweep
"""

import argparse
import copy
import itertools
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPLITS = ("development", "validation", "evaluation")


# ----------------------------------------------------------------------------- data
def load_split(feat_dir, split):
    a = np.load(os.path.join(feat_dir, f"clotho_{split}_beats.npz"), allow_pickle=True)
    t = np.load(os.path.join(feat_dir, f"clotho_{split}_t5.npz"), allow_pickle=True)
    frames = torch.from_numpy(a["frames"]).float()
    frames = F.normalize(frames, dim=-1)                       # per-frame L2, as in src/dataset.py
    off = a["offsets"]
    audio_by_name = {str(n): frames[off[i]:off[i + 1]] for i, n in enumerate(a["names"])}
    names = [str(n) for n in t["names"]]
    missing = [n for n in names if n not in audio_by_name]
    if missing:
        raise ValueError(f"{split}: {len(missing)} captioned clips have no audio features, e.g. {missing[:3]}")
    audio = [audio_by_name[n] for n in names]                  # list of (T_i, D)
    text = torch.from_numpy(t["t5_mean"]).float()              # (N, 5, 768)
    return {"names": names, "audio": audio, "text": text}


def pad_batch(clips):
    """List of (T_i, D) -> (B, T_max, D) plus a mask (B, T_max) that is True on real frames."""
    T = max(c.shape[0] for c in clips)
    D = clips[0].shape[1]
    x = torch.zeros(len(clips), T, D)
    mask = torch.zeros(len(clips), T, dtype=torch.bool)
    for i, c in enumerate(clips):
        x[i, :len(c)] = c
        mask[i, :len(c)] = True
    return x, mask


def random_crop(clip, min_len=3):
    T = clip.shape[0]
    if T <= min_len:
        return clip
    L = random.randint(min_len, T)
    s = random.randint(0, T - L)
    return clip[s:s + L]


# ---------------------------------------------------------------------------- model
class AudioHead(nn.Module):
    def __init__(self, d_in, dim, kind="mlp", dropout=0.1):
        super().__init__()
        if kind == "mlp":
            self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, dim), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(dim, dim))
        else:
            self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, dim))

    def forward_frames(self, x):            # (..., D) -> (..., dim); used frame by frame at export
        return self.net(x)

    def forward(self, x, mask):             # (B, T, D), (B, T) -> (B, dim), L2-normalized
        h = self.net(x) * mask.unsqueeze(-1)
        pooled = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(pooled, dim=-1)


class TextHead(nn.Module):
    def __init__(self, d_in, dim):
        super().__init__()
        self.proj = nn.Linear(d_in, dim)

    def forward(self, t):                   # (..., 768) -> (..., dim), L2-normalized
        return F.normalize(self.proj(t), dim=-1)


class AlignmentHeads(nn.Module):
    def __init__(self, d_audio=768, d_text=768, dim=512, audio_head="mlp", learn_temp=True, temp=0.05):
        super().__init__()
        self.audio = AudioHead(d_audio, dim, audio_head)
        self.text = TextHead(d_text, dim)
        init = math.log(1 / temp)
        if learn_temp:
            self.logit_scale = nn.Parameter(torch.tensor(init))
        else:
            self.register_buffer("logit_scale", torch.tensor(init))

    def scale(self):
        return self.logit_scale.exp().clamp(max=100)


def info_nce(a, t, scale):
    logits = scale * a @ t.T
    target = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


# ------------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, data, device, bs=256):
    """Text-to-audio retrieval: every caption (5 per clip) queries the gallery of whole clips."""
    model.eval()
    A = []
    for i in range(0, len(data["audio"]), bs):
        x, m = pad_batch(data["audio"][i:i + bs])
        A.append(model.audio(x.to(device), m.to(device)))
    A = torch.cat(A)                                             # (N, dim)
    T = model.text(data["text"].to(device))                      # (N, 5, dim)
    N = len(A)
    sims = T.reshape(N * 5, -1) @ A.T                            # (5N, N)
    target = torch.arange(N, device=device).repeat_interleave(5)
    correct = sims.gather(1, target[:, None])
    rank = (sims > correct).sum(1) + 1                           # 1 = best
    rank = rank.float()
    res = {f"R@{k}": (rank <= k).float().mean().item() * 100 for k in (1, 5, 10)}
    res["mAP@10"] = torch.where(rank <= 10, 1 / rank, torch.zeros_like(rank)).mean().item() * 100
    res["median_rank"] = rank.median().item()
    return res


# --------------------------------------------------------------------------- training
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_one(cfg, data, device, out_dir, log=print):
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    dev, val, ev = data["development"], data["validation"], data["evaluation"]
    model = AlignmentHeads(dim=cfg["dim"], audio_head=cfg["audio_head"],
                           learn_temp=cfg["learn_temp"], temp=cfg["temp"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = math.ceil(len(dev["audio"]) / cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * steps_per_epoch)

    untrained = evaluate(model, val, device)
    log(f"[{cfg['name']}] untrained heads, val: " + fmt(untrained))
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        order = list(range(len(dev["audio"])))
        random.shuffle(order)
        for i in range(0, len(order), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            clips = [random_crop(dev["audio"][j]) if cfg["crop"] else dev["audio"][j] for j in idx]
            x, m = pad_batch(clips)
            cap = torch.randint(0, 5, (len(idx),))
            t = dev["text"][idx, cap]                            # one random caption per clip
            a_emb = model.audio(x.to(device), m.to(device))
            t_emb = model.text(t.to(device))
            loss = info_nce(a_emb, t_emb, model.scale())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        v = evaluate(model, val, device)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **{f"val_{k}": x for k, x in v.items()}})
        log(f"[{cfg['name']}] epoch {epoch:3d} loss {np.mean(losses):.3f} temp {1 / model.scale().item():.4f} "
            f"val {fmt(v)} ({time.time() - t0:.1f}s)")
        if v["mAP@10"] > best:
            best, best_state, best_epoch, bad = v["mAP@10"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"[{cfg['name']}] early stop at epoch {epoch}; best epoch {best_epoch}")
                break

    model.load_state_dict(best_state)
    result = {"name": cfg["name"], "best_epoch": best_epoch,
              **{f"untrained_val_{k}": x for k, x in untrained.items()},
              **{f"val_{k}": x for k, x in evaluate(model, val, device).items()},
              **{f"eval_{k}": x for k, x in evaluate(model, ev, device).items()},
              "final_temp": 1 / model.scale().item()}
    run_dir = os.path.join(out_dir, cfg["name"])
    os.makedirs(run_dir, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": cfg},
               os.path.join(run_dir, "heads.pt"))
    json.dump({"config": cfg, "result": result, "history": history},
              open(os.path.join(run_dir, "run.json"), "w"), indent=2)
    log(f"[{cfg['name']}] best epoch {best_epoch} | val {fmt(evaluate(model, val, device))} | "
        f"eval R@1 {result['eval_R@1']:.2f} R@10 {result['eval_R@10']:.2f} mAP@10 {result['eval_mAP@10']:.2f}")
    return result


def fmt(r):
    return f"R@1 {r['R@1']:.2f} R@5 {r['R@5']:.2f} R@10 {r['R@10']:.2f} mAP@10 {r['mAP@10']:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out_dir", default="results/alignment")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--audio_head", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--fixed_temp", action="store_true", help="keep temperature fixed at --temp")
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--no_crop", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="run the 8-config grid instead of one run")
    args = ap.parse_args()

    device = pick_device()
    print("device:", device)
    data = {s: load_split(os.path.expanduser(args.feat_dir), s) for s in SPLITS}
    print({s: len(d["names"]) for s, d in data.items()})
    os.makedirs(args.out_dir, exist_ok=True)

    base = dict(dim=args.dim, audio_head=args.audio_head, learn_temp=not args.fixed_temp, temp=args.temp,
                crop=not args.no_crop, epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                lr=args.lr, wd=args.wd, seed=args.seed)
    if args.sweep:
        configs = []
        for dim, learn, crop in itertools.product((256, 512), (False, True), (True, False)):
            c = dict(base, dim=dim, learn_temp=learn, crop=crop)
            c["name"] = f"d{dim}_{'learnT' if learn else 'fixT'}_{'crop' if crop else 'nocrop'}_{c['audio_head']}"
            configs.append(c)
    else:
        base["name"] = (f"d{base['dim']}_{'learnT' if base['learn_temp'] else 'fixT'}_"
                        f"{'crop' if base['crop'] else 'nocrop'}_{base['audio_head']}")
        configs = [base]

    results = [train_one(c, data, device, args.out_dir) for c in configs]
    results.sort(key=lambda r: r["val_mAP@10"], reverse=True)
    keys = ["name", "best_epoch", "val_mAP@10", "val_R@1", "val_R@10", "eval_R@1", "eval_R@5", "eval_R@10",
            "eval_mAP@10", "untrained_val_mAP@10", "final_temp"]
    with open(os.path.join(args.out_dir, "summary.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in results:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    print("\nRanked by validation mAP@10 (pick the top one; report its eval_ numbers):")
    for r in results:
        print(f"  {r['name']:30s} val mAP@10 {r['val_mAP@10']:6.2f} | eval R@1 {r['eval_R@1']:5.2f} "
              f"R@10 {r['eval_R@10']:5.2f} | untrained val mAP@10 {r['untrained_val_mAP@10']:.2f}")


if __name__ == "__main__":
    main()