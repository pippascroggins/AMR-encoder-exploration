"""Stage 1 of ablation A7: contrastive fine-tuning of BEATs (top layers or LoRA) on Clotho.

Same loss, batching, crop augmentation and project-then-pool audio head as alignment/train_alignment.py.
The difference: BEATs runs on the raw 1 s windows, and its trainable parts update together with the heads.
Heads start from alignment/heads/d512_fixT_crop_mlp.pt. Text uses the frozen T5 means from the feature folder.

Examples:
  python alignment/finetune_beats.py --option top2 --feat_dir /content/feats \
      --audio_root /content/clotho_audio --out_dir /content/drive/MyDrive/amr_runs/A7_beats_ft

Run folder: <out_dir>/<option>/
  resume_state.pt     written after every epoch (atomic). Rerunning the same command resumes.
  best_heads.pt       best heads so far, same format as train_alignment.py (export_aligned.py reads it)
  best_beats_ft.pt    best fine-tuned BEATs weights (feature_extraction.beats_ft.load_ft reads it)
  train.log, config.json, results.json
  DONE                written last, only after results.json. A folder with DONE is left alone.

Note: BEATs always runs in eval mode (no dropout, no layer drop), as in the frozen pipeline.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from alignment.train_alignment import AlignmentHeads, evaluate, info_nce  # noqa: E402
from feature_extraction.beats_ft import apply_option, atomic_save, save_ft, trainable_state  # noqa: E402
from feature_extraction.extract_beats import load_audio, load_beats, to_windows  # noqa: E402

WIN = 16000


def fmt(r):
    return f"R@1 {r['R@1']:.2f} R@5 {r['R@5']:.2f} R@10 {r['R@10']:.2f} mAP@10 {r['mAP@10']:.2f}"


def log_line(run_dir, msg):
    print(msg, flush=True)
    with open(os.path.join(run_dir, "train.log"), "a") as f:
        f.write(msg + "\n")


# ----------------------------------------------------------------------------- data
def load_split_text(feat_dir, audio_root, split):
    """Audio paths (in the order of the T5 file) and mean-pooled T5 caption embeddings (N, 5, 768)."""
    t = np.load(os.path.join(feat_dir, f"clotho_{split}_t5.npz"), allow_pickle=True)
    names = [str(n) for n in t["names"]]
    paths = [os.path.join(audio_root, split, n) for n in names]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{split}: {len(missing)} audio files missing, e.g. {missing[:3]}")
    return paths, torch.from_numpy(t["t5_mean"]).float()


class ClipWindows(Dataset):
    """Decodes a clip and returns (index, (T, 16000) windows)."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return i, to_windows(load_audio(self.paths[i]))


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def crop_windows(w, rng, min_len=3):
    """Random contiguous run of >= 3 windows, as random_crop in train_alignment.py (frames = windows)."""
    T = w.shape[0]
    if T <= min_len:
        return w
    L = rng.randint(min_len, T)
    s = rng.randint(0, T - L)
    return w[s:s + L]


# ---------------------------------------------------------------------------- encoding
def encode(beats, wins, device, amp):
    """List of (T_i, 16000) windows -> list of (T_i, 768) per-frame L2-normalized BEATs features.
    The mean over output tokens follows feature_extraction/extract_beats.py exactly."""
    sizes = [w.shape[0] for w in wins]
    x = torch.cat(wins).to(device, non_blocking=True)
    pad = torch.zeros(x.shape, dtype=torch.bool, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.startswith("cuda")):
        feats, _ = beats.extract_features(x, padding_mask=pad)
    frames = F.normalize(feats.mean(1).float(), dim=-1)
    return list(torch.split(frames, sizes))


def pad_device(frames, device):
    """List of (T_i, D) on device -> (B, T_max, D) and a mask; differentiable."""
    T = max(f.shape[0] for f in frames)
    B, D = len(frames), frames[0].shape[1]
    x = torch.zeros(B, T, D, device=device)
    m = torch.zeros(B, T, dtype=torch.bool, device=device)
    for i, f in enumerate(frames):
        x[i, :f.shape[0]] = f
        m[i, :f.shape[0]] = True
    return x, m


@torch.no_grad()
def embed_frames(beats, paths, device, num_workers=4, bs_clips=16):
    """Frozen-style embedding of every clip, in fp32, for evaluate()."""
    out = [None] * len(paths)
    dl = DataLoader(ClipWindows(paths), batch_size=bs_clips, shuffle=False,
                    collate_fn=collate, num_workers=num_workers)
    for idxs, wins in dl:
        for i, f in zip(idxs, encode(beats, wins, device, amp=False)):
            out[i] = f.cpu()
    return out


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--option", required=True, help="top1, top2 or lora<rank> (e.g. lora8)")
    ap.add_argument("--feat_dir", required=True, help="folder with clotho_<split>_t5.npz")
    ap.add_argument("--audio_root", default="/content/clotho_audio", help="folder with development/validation/evaluation")
    ap.add_argument("--heads", default="alignment/heads/d512_fixT_crop_mlp.pt")
    ap.add_argument("--out_dir", required=True, help="run root; a subfolder per option is created")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_clips", type=int, default=64, help="64 for top-k; use 32 for LoRA (activation memory)")
    ap.add_argument("--lr_beats", type=float, default=1e-5)
    ap.add_argument("--lr_heads", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--no_crop", action="store_true")
    ap.add_argument("--no_amp", action="store_true", help="disable bfloat16 autocast in training")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = not args.no_amp
    run_dir = os.path.join(args.out_dir, args.option)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "DONE")):
        print(f"{run_dir} already has DONE: nothing to do")
        return
    if not os.path.exists(os.path.join(run_dir, "config.json")):
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "device": device}, f, indent=2)
    log_line(run_dir, f"device {device} | option {args.option} | seed {args.seed} | amp {amp} | crop {not args.no_crop}")

    # heads (start point), in the same format as train_alignment.py
    heads_ck = torch.load(args.heads, map_location="cpu", weights_only=False)
    hc = heads_ck["config"]
    heads = AlignmentHeads(dim=hc["dim"], audio_head=hc["audio_head"],
                           learn_temp=hc["learn_temp"], temp=hc["temp"]).to(device)
    heads.load_state_dict(heads_ck["state_dict"])

    tr_paths, tr_text = load_split_text(args.feat_dir, args.audio_root, "development")
    va_paths, va_text = load_split_text(args.feat_dir, args.audio_root, "validation")
    ev_paths, ev_text = load_split_text(args.feat_dir, args.audio_root, "evaluation")
    log_line(run_dir, f"clips: development {len(tr_paths)}, validation {len(va_paths)}, evaluation {len(ev_paths)}")

    beats = load_beats(device=device)                      # stock BEATs, eval mode
    # Check: the stock encoder, run on the fly, should reproduce the frozen-feature numbers (val mAP@10 about 18.5)
    frozen_val = evaluate(heads, {"audio": embed_frames(beats, va_paths, device, args.num_workers), "text": va_text}, device)
    log_line(run_dir, f"frozen check, val (stock BEATs on the fly): {fmt(frozen_val)}")

    n_train = apply_option(beats, args.option)
    log_line(run_dir, f"trainable parameters: BEATs {n_train:,} + heads {sum(p.numel() for p in heads.parameters()):,}")

    beats_params = [p for p in beats.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": beats_params, "lr": args.lr_beats},
                             {"params": list(heads.parameters()), "lr": args.lr_heads}], weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(tr_paths) / args.batch_clips)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    state = {"epoch": -1, "best": -1.0, "best_epoch": 0, "bad": 0, "history": []}

    resume = os.path.join(run_dir, "resume_state.pt")
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        beats.load_state_dict(ck["beats"], strict=False)
        heads.load_state_dict(ck["heads"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        log_line(run_dir, f"RESUMING after epoch {state['epoch'] + 1} (best val mAP@10 {state['best']:.2f} "
                          f"at epoch {state['best_epoch']})")

    text_tr = tr_text
    for epoch in range(state["epoch"] + 1, args.epochs):
        if state["bad"] >= args.patience:
            break
        t0 = time.time()
        heads.train()
        beats.eval()                                        # BEATs: no dropout, no layer drop
        g = torch.Generator()
        g.manual_seed(args.seed * 1000 + epoch)              # epoch-level determinism, resume-safe
        rng = random.Random(args.seed * 1000 + epoch)
        loader = DataLoader(ClipWindows(tr_paths), batch_size=args.batch_clips, shuffle=True,
                            generator=g, collate_fn=collate, num_workers=args.num_workers)
        losses = []
        for idxs, wins in loader:
            wins = [w if args.no_crop else crop_windows(w, rng) for w in wins]
            caps = torch.tensor([rng.randrange(5) for _ in idxs])     # one random caption per clip
            ii = torch.tensor(idxs)
            frames = encode(beats, wins, device, amp)
            x, m = pad_device(frames, device)
            a = heads.audio(x, m)
            t = heads.text(text_tr[ii, caps].to(device))
            loss = info_nce(a, t, heads.scale())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        frames_val = embed_frames(beats, va_paths, device, args.num_workers)
        v = evaluate(heads, {"audio": frames_val, "text": va_text}, device)

        state["epoch"] = epoch
        if v["mAP@10"] > state["best"]:
            state.update(best=v["mAP@10"], best_epoch=epoch + 1, bad=0)
            atomic_save({"state_dict": {k: x.cpu() for k, x in heads.state_dict().items()}, "config": hc},
                        os.path.join(run_dir, "best_heads.pt"))
            save_ft(beats, args.option, os.path.join(run_dir, "best_beats_ft.pt"),
                    extra={"epoch": epoch + 1, "val_mAP@10": v["mAP@10"]})
        else:
            state["bad"] += 1
        sec = time.time() - t0
        state["history"].append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val": v, "sec": sec})
        # full training state, every epoch (written atomically; a disconnect loses at most one epoch)
        atomic_save({"beats": trainable_state(beats), "heads": heads.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "state": state}, resume)
        log_line(run_dir, f"[epoch {epoch + 1:3d}] loss {np.mean(losses):.3f} temp {1 / heads.scale().item():.4f} "
                          f"val {fmt(v)} ({sec:.0f}s)")

    # ---- final: best checkpoint on validation and evaluation
    heads.load_state_dict(torch.load(os.path.join(run_dir, "best_heads.pt"), map_location=device,
                                     weights_only=False)["state_dict"])
    best_b = torch.load(os.path.join(run_dir, "best_beats_ft.pt"), map_location="cpu", weights_only=True)
    beats.load_state_dict(best_b["state_dict"], strict=False)
    val = evaluate(heads, {"audio": embed_frames(beats, va_paths, device, args.num_workers), "text": va_text}, device)
    ev = evaluate(heads, {"audio": embed_frames(beats, ev_paths, device, args.num_workers), "text": ev_text}, device)
    secs = [h["sec"] for h in state["history"]]
    results = {"option": args.option, "trainable_params_beats": n_train,
               "best_epoch": state["best_epoch"], "epochs_run": len(state["history"]),
               "mean_sec_per_epoch": float(np.mean(secs)) if secs else None,
               "frozen_check_val": frozen_val, "val": val, "eval": ev, "history": state["history"]}
    tmp = os.path.join(run_dir, "results.json.tmp")
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, os.path.join(run_dir, "results.json"))
    log_line(run_dir, f"best epoch {state['best_epoch']} | val {fmt(val)} | eval {fmt(ev)}")
    with open(os.path.join(run_dir, "DONE"), "w") as f:
        f.write(json.dumps({"best_epoch": state["best_epoch"], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}))


if __name__ == "__main__":
    main()
